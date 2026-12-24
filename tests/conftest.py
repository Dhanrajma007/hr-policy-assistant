import itertools
import re
import zlib

import numpy as np
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app import store
from app.config import DOCUMENTS, Settings
from app.ingest import ingest

FAKE_KEY = "gsk_FAKE_TEST_KEY_never_real_123"


class ScriptedModel(BaseChatModel):
    """Chat model that replays scripted replies; a reply may be a function of the messages."""

    replies: list

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self.replies.pop(0)
        if callable(reply):
            reply = reply(messages)
        if isinstance(reply, str):
            reply = AIMessage(content=reply)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, tools, **kwargs):
        return self

    @property
    def _llm_type(self):
        return "scripted"


def tool_call(name, **args):
    call_id = f"call_{next(CALL_IDS)}"
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


CALL_IDS = itertools.count()


def word_spans(text):
    return [match.span() for match in re.finditer(r"\S+", text)]


class FakeEmbedder:
    """Bag-of-words vectors, so tests need no model or network."""

    def __init__(self, model_name="fake"):
        pass

    token_spans = staticmethod(word_spans)

    def embed_documents(self, texts):
        vectors = np.zeros((len(texts), 64), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % 64] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)

    def embed_query(self, query):
        return self.embed_documents([query])


def make_pdf(path, pages):
    """Write a minimal PDF; each page is a list of lines, and "" leaves a gap."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    page_ids = []
    for lines in pages:
        stream = "".join(
            f"BT /F1 12 Tf 50 {750 - 14 * row} Td ({line}) Tj ET\n"
            for row, line in enumerate(lines) if line
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}endstream")
        objects.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objects)} 0 R >>")
        page_ids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(page_ids)}] /Count {len(page_ids)} >>"

    data, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(data))
        data += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(data)
    data += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    data += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode()
    data += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    path.write_bytes(data)


@pytest.fixture
def settings(tmp_path):
    policy_dir = tmp_path / "policies"
    policy_dir.mkdir()
    for domain, name in DOCUMENTS.items():
        make_pdf(policy_dir / name, [
            [f"{domain} rules page one.", "", "", f"Second paragraph about {domain}."],
            [f"{domain} appendix page two.", "", "", "Closing paragraph."],
        ])
    return Settings(
        policy_dir=policy_dir, data_dir=tmp_path / "data", log_dir=tmp_path / "logs",
        embed_model="fake", chunk_delimiter="\n\n", chunk_size=400, chunk_overlap=80,
        secrets_file=tmp_path / "hr-agent.env",
    )


@pytest.fixture
def library(settings):
    ingest(settings, FakeEmbedder)
    return store.PolicyLibrary(store.check_ready(settings), FakeEmbedder())
