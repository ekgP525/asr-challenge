"""Campus training-sentence generator: particles, disjointness from the evaluation set, balance."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "scripts"))
import campus_train_sentences as C  # noqa: E402


def test_josa_follows_the_final_consonant():
    assert C.josa("수강신청", "은") == "수강신청은" and C.josa("휴학 연장", "은") == "휴학 연장은"
    assert C.josa("성적 정정", "이") == "성적 정정이" and C.josa("교환학생", "이") == "교환학생이"
    assert C.josa("기숙사", "은") == "기숙사는" and C.josa("기숙사", "이") == "기숙사가" and C.josa("기숙사", "을") == "기숙사를"
    assert C.josa("팔달관", "으로") == "팔달관으로" and C.josa("기숙사", "으로") == "기숙사로" and C.josa("호텔", "으로") == "호텔로"
    assert C.fill("{X은} 언제야?", "중간고사") == "중간고사는 언제야?"


def test_generated_sentences_are_disjoint_from_the_evaluation_set():
    rows, _, _ = C.generate(300, seed=1, max_sim=0.5, eval_path=C.EVAL_TSV, per_term=6)
    eval_norm = {C.norm(t) for t in C.read_eval(C.EVAL_TSV)}
    eval_bi = [C.bigrams(t) for t in C.read_eval(C.EVAL_TSV)]
    assert len(rows) == 300
    for _, _, text in rows:
        assert C.norm(text) not in eval_norm
        assert not C.too_close(text, eval_bi, 0.5)
        assert text.endswith(("?", ".")) and "{" not in text


def test_categories_are_balanced_and_every_frame_type_exists():
    rows, _, _ = C.generate(500, seed=2, max_sim=0.5, eval_path=C.EVAL_TSV, per_term=8)
    cats = {}
    for cat, _, _ in rows:
        cats[cat] = cats.get(cat, 0) + 1
    assert set(cats) == set(C.TERMS) and max(cats.values()) - min(cats.values()) <= 1
    for terms in C.TERMS.values():
        for _, types in terms:
            for t in types.split():
                assert t in C.FRAMES, t
