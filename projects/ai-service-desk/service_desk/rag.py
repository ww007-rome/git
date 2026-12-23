"""中文友好的本地检索增强（BM25）与抽取式引用回答。

无需向量库或联网即可运行：把知识文档按小节切块，以汉字 uni/bi-gram 和英文词
建立 BM25 索引。配置大模型后，召回的片段会作为受限上下文交给模型作答；否则
直接从最高相关片段抽取原句，降低编造风险。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config


_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.+-]*|\d+|[\u4e00-\u9fff]+")
_STOP_CHARS = set("的了是在和与及或就都也很而及把被让给向从对为以于之其这那哪我你您他她它们吗呢啊吧呀哦请想可要否有个一些么怎如何什吗")
_STOP_BIGRAMS = {"怎么", "如何", "什么", "请问", "可以", "是否", "需要", "一下", "我们", "你们", "这个", "那个", "多少", "多久", "哪里", "哪些"}
_QUERY_STOP_PHRASES = [
    "可不可以", "能不能", "请问一下", "有什么", "是多少", "怎么办", "怎么样", "告诉我", "帮我查", "帮我",
    "我想", "我要", "我们公司", "公司", "企业", "帮我看看", "查询一下", "请问", "如何", "怎么", "怎样",
    "什么", "哪些", "哪里", "哪个", "多久", "多少", "几点", "几天", "是否", "能否", "可以", "需要",
    "应该", "一下", "一次", "使用", "查询", "帮我查一下", "对于", "关于", "流程", "规定", "制度",
]
_QUERY_SYNONYMS = {
    "笔记本电脑": "电脑", "笔记本": "电脑", "开不了机": "无法开机", "不能开机": "无法开机",
    "打不开机": "无法开机", "连不上网": "无法上网", "连不了网": "无法上网",
    "账号被锁": "账号锁定", "账户被锁": "账号锁定", "帐号": "账号", "账户": "账号",
}


def query_keywords(query: str) -> list[str]:
    """抽取用于“相关性覆盖”判断的实词片段，过滤疑问词和常见泛词。"""
    text = query.lower()
    for source, target in _QUERY_SYNONYMS.items():
        text = text.replace(source.lower(), target)
    for phrase in sorted(_QUERY_STOP_PHRASES, key=len, reverse=True):
        text = text.replace(phrase, "|")
    # 单字语气词通常只是边界噪声；去掉后再形成二字词。
    keywords: list[str] = []
    for part in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text):
        if re.fullmatch(r"[a-z0-9]+", part):
            if len(part) >= 2 and part not in {"the", "and", "for", "with", "how", "what", "is", "to"}:
                keywords.append(part)
            continue
        chunk = part.strip("的了呢啊呀吧哦吗嘛")
        chunk = re.sub(r"^(?:想|要|我|你|您|这|那|把|请)+", "", chunk)
        if len(chunk) < 2:
            continue
        if len(chunk) <= 5:
            keywords.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
        else:
            # 长句先按语气词切开，避免过多跨词组合。
            for sub in re.split(r"[的了呢啊呀吧哦吗嘛]", chunk):
                if len(sub) >= 2:
                    keywords.extend(sub[i : i + 2] for i in range(len(sub) - 1))
    return list(dict.fromkeys(keywords))


def _coverage(query: str, text: str) -> tuple[float, list[str]]:
    keywords = query_keywords(query)
    if not keywords:
        return 0.0, []
    compact = re.sub(r"\s+", "", text.lower())
    matched = [word for word in keywords if word in compact]
    return len(matched) / len(keywords), matched


def tokenize(text: str) -> list[str]:
    """中文保留单字与相邻二字组合，英文/数字保留原词。"""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text or ""):
        piece = match.group(0)
        if re.fullmatch(r"[\u4e00-\u9fff]+", piece):
            chars = list(piece)
            tokens.extend(ch for ch in chars if ch not in _STOP_CHARS)
            for left, right in zip(chars, chars[1:]):
                bigram = left + right
                if bigram not in _STOP_BIGRAMS and left not in _STOP_CHARS and right not in _STOP_CHARS:
                    tokens.append(bigram)
        else:
            low = piece.lower().strip("._-+")
            if len(low) >= 1 and low not in {"the", "and", "for", "with", "how", "what", "is", "to"}:
                tokens.append(low)
    return tokens


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    source: str
    text: str
    tokens: list[str]

    def to_citation(self, index: int) -> dict[str, Any]:
        compact = " ".join(self.text.split())
        excerpt = compact[:150] + ("…" if len(compact) > 150 else "")
        return {
            "index": index,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "section": self.section,
            "excerpt": excerpt,
            "source": self.source,
        }


class KnowledgeBase:
    def __init__(self, kb_dir: Path | str = config.KB_DIR, *, chunk_chars: int = 430) -> None:
        self.kb_dir = Path(kb_dir)
        self.chunk_chars = chunk_chars
        self.chunks: list[Chunk] = []
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._doc_lengths: list[int] = []
        self._avg_length = 1.0
        self._load()

    def _load(self) -> None:
        files = sorted(self.kb_dir.glob("*.md"))
        for path in files:
            raw = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
            title_match = re.search(r"^#\s+(.+?)\s*$", raw, flags=re.MULTILINE)
            doc_title = title_match.group(1).strip() if title_match else path.stem
            doc_id = path.stem.split("_", 1)[0]
            sections = re.split(r"(?m)^##\s+", raw)
            for section_index, block in enumerate(sections[1:], start=1):
                lines = block.splitlines()
                if not lines:
                    continue
                heading = lines[0].strip()
                body = "\n".join(lines[1:]).strip()
                body = re.sub(r"(?m)^>\s?.*$", "", body).strip()
                if not body:
                    continue
                for piece_index, piece in enumerate(self._split_body(body), start=1):
                    chunk_id = f"{doc_id}#{section_index:02d}-{piece_index}"
                    tokens = tokenize(f"{doc_title} {heading} {piece}")
                    self.chunks.append(
                        Chunk(
                            chunk_id=chunk_id,
                            doc_id=doc_id,
                            doc_title=doc_title,
                            section=heading,
                            source=path.name,
                            text=piece,
                            tokens=tokens,
                        )
                    )
        self._build_index()
        if not self.chunks:
            raise RuntimeError(f"知识库为空：{self.kb_dir}")

    def _split_body(self, body: str) -> list[str]:
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
        pieces: list[str] = []
        current = ""
        for paragraph in paragraphs:
            if len(paragraph) > self.chunk_chars:
                # 长段落按句号边界折叠；单句极长时按硬长度裁切。
                sentences = [s for s in re.split(r"(?<=[。！？；!?;])", paragraph) if s.strip()]
            else:
                sentences = [paragraph]
            sized_sentences: list[str] = []
            for sentence in sentences:
                if len(sentence) > self.chunk_chars:
                    sized_sentences.extend(
                        sentence[start : start + self.chunk_chars]
                        for start in range(0, len(sentence), self.chunk_chars)
                    )
                else:
                    sized_sentences.append(sentence)
            for sentence in sized_sentences:
                if current and len(current) + len(sentence) + 1 > self.chunk_chars:
                    pieces.append(current.strip())
                    current = sentence
                else:
                    current = f"{current}\n{sentence}".strip()
        if current:
            pieces.append(current.strip())
        return pieces or [body]

    def _build_index(self) -> None:
        self._postings = {}
        self._doc_lengths = []
        for idx, chunk in enumerate(self.chunks):
            counts = Counter(chunk.tokens)
            self._doc_lengths.append(len(chunk.tokens))
            for token, freq in counts.items():
                self._postings.setdefault(token, []).append((idx, freq))
        self._avg_length = sum(self._doc_lengths) / max(1, len(self._doc_lengths))

    def _idf(self, token: str) -> float:
        df = len(self._postings.get(token, []))
        return math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))

    def search(self, query: str, *, top_k: int = 4, threshold: float = 0.0) -> list[dict[str, Any]]:
        """返回 BM25 召回结果，confidence 归一到 [0, 1)。"""
        q_tokens = list(dict.fromkeys(tokenize(query)))
        scores = [0.0] * len(self.chunks)
        k1, b = 1.5, 0.75
        for token in q_tokens:
            postings = self._postings.get(token)
            if not postings:
                continue
            idf = self._idf(token)
            for idx, tf in postings:
                dl = self._doc_lengths[idx]
                denom = tf + k1 * (1 - b + b * dl / self._avg_length)
                scores[idx] += idf * tf * (k1 + 1) / denom
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results = []
        for idx in ranked:
            raw = scores[idx]
            if raw <= 0:
                break
            base_confidence = 1 - math.exp(-raw / 4.5)
            coverage, _matched = _coverage(query, self.chunks[idx].text + " " + self.chunks[idx].section)
            # BM25 排序好不代表真的回答了问题：实词覆盖率低时强制降置信度。
            confidence = round(base_confidence * coverage, 3)
            if confidence < threshold:
                continue
            chunk = self.chunks[idx]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "doc_title": chunk.doc_title,
                    "section": chunk.section,
                    "source": chunk.source,
                    "text": chunk.text,
                    "score": round(raw, 4),
                    "confidence": confidence,
                    "coverage": round(coverage, 3),
                }
            )
            if len(results) >= top_k:
                break
        return results

    def citations(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        result = []
        for index, hit in enumerate(hits, start=1):
            compact = " ".join(hit["text"].split())
            excerpt = compact[:170] + ("…" if len(compact) > 170 else "")
            result.append(
                {
                    "index": index,
                    "chunk_id": hit["chunk_id"],
                    "doc_id": hit["doc_id"],
                    "doc_title": hit["doc_title"],
                    "section": hit["section"],
                    "excerpt": excerpt,
                    "source": hit["source"],
                    "confidence": hit["confidence"],
                }
            )
        return result

    def extractive_answer(self, query: str, hits: list[dict[str, Any]]) -> str:
        """从最高相关片段里挑出与问题重合度最高的 1–2 句，并附 [1]。"""
        if not hits:
            return ""
        top = hits[0]
        query_tokens = set(tokenize(query))
        sentences = [
            re.sub(r"^[\s\-*•\d.、]+", "", s).strip()
            for s in re.split(r"(?<=[。！？；!?;])|\n+", top["text"])
        ]
        sentences = [s for s in sentences if len(s) >= 6]
        if not sentences:
            sentences = [" ".join(top["text"].split())]
        scored = []
        for position, sentence in enumerate(sentences):
            tokens = set(tokenize(sentence))
            overlap = len(query_tokens & tokens)
            score = overlap / (math.sqrt(len(tokens)) + 1) + (0.04 if position == 0 else 0)
            scored.append((score, position, sentence))
        chosen = sorted(sorted(scored, key=lambda x: x[0], reverse=True)[:2], key=lambda x: x[1])
        answer = "".join(item[2] for item in chosen).strip()
        if len(answer) > 300:
            answer = answer[:299].rstrip("，、；") + "…"
        return f"{answer} [1]"

    def __len__(self) -> int:
        return len(self.chunks)


def build_context(hits: list[dict[str, Any]]) -> str:
    blocks = []
    for index, hit in enumerate(hits, start=1):
        blocks.append(
            f"[{index}] 《{hit['doc_title']}》· {hit['section']}\n{hit['text']}"
        )
    return "\n\n".join(blocks)
