from app.config import DOCUMENTS
from app.orchestrator import FIXED_REPLIES
from evals.run import score_reply

TRAVEL = DOCUMENTS["travel"]


def test_policy_reply_is_scored_on_route_citation_and_keywords():
    item = {"type": "policy", "expect": {"travel": [2]}, "keywords": ["30"]}
    good = {"answer": "Within 30 days.", "domains": ["travel"],
            "citations": [{"file": TRAVEL, "page": 2}]}
    wrong_page = {"answer": "Soon.", "domains": ["leave"], "citations": [{"file": TRAVEL, "page": 1}]}

    assert score_reply(item, good) == {"route_ok": True, "citation_ok": True, "keyword_ok": True}
    assert score_reply(item, wrong_page) == {"route_ok": False, "citation_ok": False, "keyword_ok": False}


def test_non_policy_reply_must_be_fixed_and_uncited():
    item = {"type": "personal_data"}
    reply = {"answer": FIXED_REPLIES["personal_data"], "domains": [], "citations": []}
    cited = dict(reply, citations=[{"file": TRAVEL, "page": 2}])

    assert all(score_reply(item, reply).values())
    assert not score_reply(item, cited)["citation_ok"]
