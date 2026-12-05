#!/usr/bin/env python3
"""Campus-terminology sentences for TTS *training* data (not evaluation).

    python data/scripts/campus_train_sentences.py --n 2000     # -> data/campus_train_sentences.tsv

The evaluation scenario set (data/eval/campus_sentences.tsv, 100 hand-written questions) must stay disjoint, so
this generator composes sentences from term phrases x question frames (same 10 categories, same spoken style:
numbers in Korean words, 반말/해요체/합쇼체 mixed), then drops anything equal or too close to an evaluation
sentence (character-bigram Jaccard >= --max-sim).

Every term phrase carries the frame types that read naturally for it:
  T  date/period            Th opening hours          P  where to do / look it up    L  physical location
  H  procedure              C  eligibility             V  yes/no "can I" (verbal noun)  D  document
  O  course noun            Nc credits   Ng grade/GPA   Np percent   Nk count   Ns semesters   Nm money   Ni interval

Output columns: id, category, terms, text   (same layout as the evaluation tsv; `terms` = the term phrase)
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EVAL_TSV = os.path.join(ROOT, "data", "eval", "campus_sentences.tsv")
OUT_TSV = os.path.join(ROOT, "data", "campus_train_sentences.tsv")   # small, committed (data/train/ is git-ignored)


# --------------------------------------------------------------------------- #
# Korean particles
# --------------------------------------------------------------------------- #
def _batchim(word: str) -> bool:
    """True if the last Hangul syllable ends in a consonant (받침)."""
    for ch in reversed(word):
        o = ord(ch)
        if 0xAC00 <= o <= 0xD7A3:
            return (o - 0xAC00) % 28 != 0
        if ch.isalnum():
            break
    return False


def josa(word: str, kind: str) -> str:
    table = {"은": ("은", "는"), "이": ("이", "가"), "을": ("을", "를"), "과": ("과", "와"), "으로": ("으로", "로")}
    with_b, without_b = table[kind]
    if kind == "으로" and word and 0xAC00 <= ord(word[-1]) <= 0xD7A3 and (ord(word[-1]) - 0xAC00) % 28 == 8:
        return word + "로"                     # ㄹ 받침 -> 로
    return word + (with_b if _batchim(word) else without_b)


def fill(frame: str, term: str) -> str:
    """Replace {X}, {X은}, {X이}, {X을}, {X과}, {X으로} in a frame."""
    return re.sub(r"\{X(은|이|을|과|으로)?\}", lambda m: josa(term, m.group(1)) if m.group(1) else term, frame)


# --------------------------------------------------------------------------- #
# term phrases: category -> [(phrase, "type type ...")]
# --------------------------------------------------------------------------- #
TERMS = {
    "수강신청": [
        ("수강신청", "T P H"), ("수강신청 기간", "T"), ("수강정정", "T P H"), ("수강정정 기간", "T"), ("수강철회", "T P H V C"),
        ("수강철회 기간", "T"), ("예비 수강신청", "T P H"), ("장바구니 신청", "T P H"), ("계절학기 수강신청", "T P H V"),
        ("재수강 신청", "T P H C"), ("재수강", "V C"), ("초과 학점 신청", "T P H C"), ("수강 가능 학점", "Nc"), ("한 학기 최대 신청 학점", "Nc"),
        ("선수과목", "O"), ("강의계획서", "P"), ("수강 대기 신청", "T P H V"), ("증원 요청", "T P H V"), ("타과 과목 수강", "V C"),
        ("대학원 과목 수강", "V C"), ("청강 신청", "T P H V"), ("수강신청 정원", "P Nk"), ("분반 변경", "T P H V"),
        ("수강신청 변경", "T P H V"), ("교양 과목 수강신청", "T P H"),
    ],
    "성적": [
        ("성적 확인", "T P H"), ("성적 공개", "T"), ("성적 이의신청", "T P H V"), ("성적 이의신청 기간", "T"), ("성적 정정", "T P H V"),
        ("성적표 출력", "P H"), ("평점 평균 계산", "H P"), ("학사경고 기준", "P Ng"), ("학사경고", "C"), ("성적우수 장학금 기준", "P Ng"),
        ("상대평가 과목", "O"), ("절대평가 과목", "O"), ("출석 점수 반영 비율", "Np P"), ("재수강 성적 상한", "Ng P"), ("성적 열람", "T P H"),
        ("성적 포기 신청", "T P H V C"), ("학점 포기", "T P H V C"), ("패스 논패스 과목", "O"), ("성적 산출 방식", "P"),
        ("성적 평가 기준", "P"), ("과제 점수 반영 비율", "Np P"), ("학점 인정 기준", "P"),
    ],
    "휴학·복학": [
        ("휴학 신청", "T P H V"), ("휴학 신청 기간", "T"), ("일반휴학", "V C H"), ("군휴학", "H D C V"), ("질병휴학", "H D C V"),
        ("창업휴학", "H C V"), ("육아휴학", "H C V"), ("휴학 연장", "T P H V"), ("휴학 가능 학기", "Ns"), ("복학 신청", "T P H V"),
        ("복학 신청 기간", "T"), ("복학 후 수강신청", "T H"), ("휴학 중 계절학기 수강", "V"), ("휴학 중 등록금 환불", "V Nm"),
        ("자퇴 신청", "T P H V"), ("재입학 신청", "T P H V C"), ("휴학 승인 확인", "P H"), ("복학 등록금 납부", "T P H"),
        ("학기 중 휴학", "V C"), ("휴학 신청 서류", "D"), ("복학 신청 서류", "D"), ("휴학 기간 연장 신청", "T P H V"),
    ],
    "졸업": [
        ("졸업요건", "P"), ("졸업 이수학점", "Nc P"), ("졸업사정", "T H"), ("졸업사정 결과", "T P"), ("조기졸업", "H C V"),
        ("조기졸업 신청", "T P H C"), ("졸업유예", "H C V"), ("졸업유예 신청", "T P H"), ("졸업논문 제출", "T P H"), ("졸업논문 심사", "T"),
        ("졸업작품 대체", "V C"), ("영어 졸업인증", "H C V"), ("졸업인증 기준 점수", "Ng P"), ("졸업 신청", "T P H"), ("학위수여식", "T L"),
        ("학위증 수령", "T P H"), ("수료 처리", "H C"), ("졸업예정자 확인", "P H"), ("전공 이수학점", "Nc P"), ("교양 이수학점", "Nc P"),
        ("졸업 학점 확인", "P H"), ("졸업 요건 상담", "T P H"),
    ],
    "전공": [
        ("복수전공 신청", "T P H C V"), ("복수전공", "V C"), ("부전공 신청", "T P H C V"), ("부전공 이수학점", "Nc P"), ("전과 신청", "T P H C V"),
        ("전과", "V C"), ("전공 배정", "T H"), ("전공필수 과목", "O"), ("전공선택 과목", "O"), ("교양필수 과목", "O"),
        ("연계전공", "P C V"), ("융합전공 신청", "T P H C V"), ("전공 변경", "T P H C V"), ("전공 진입 요건", "P Ng"), ("자기설계전공", "H C V"),
        ("마이크로전공", "H C V"), ("전공 포기", "T P H V"), ("파란학기 학점 인정", "V Nc"), ("다산학부대학 교양 과목", "O P"),
        ("전공 심화과정", "H C V"), ("복수전공 이수학점", "Nc P"), ("전공 기초 과목", "O"),
    ],
    "장학·등록": [
        ("등록금 납부", "T P H"), ("등록금 납부 기간", "T"), ("등록금 분할납부", "T P H V"), ("등록금 고지서", "P D"), ("추가 등록", "T P H V"),
        ("국가장학금 신청", "T P H"), ("국가장학금", "C V"), ("성적우수 장학금 신청", "T P H V"), ("근로장학생 지원", "T P H"),
        ("근로장학생", "C V"), ("장학금 신청 기간", "T"), ("장학금 지급일", "T"), ("학자금 대출", "T P H V"), ("장학금 이중수혜 기준", "P"),
        ("장학금 수혜 기준", "P Ng"), ("등록금 환불", "T P H V Nm"), ("등록금 감면", "C V"), ("교내 장학금 종류", "P"), ("생활비 장학금", "C V"),
        ("등록 확인", "P H"), ("초과학기 등록금", "Nm P"), ("등록금 금액", "Nm P"), ("장학금 신청 서류", "D"),
    ],
    "시험·수업": [
        ("중간고사", "T"), ("중간고사 기간", "T"), ("기말고사", "T"), ("기말고사 시간표", "P"), ("추가시험", "H C V"),
        ("추가시험 신청", "T P H"), ("공결 신청", "T P H D V"), ("예비군 공결", "H D V"), ("출석 인정 기준", "P"), ("결석 허용 횟수", "Nk"),
        ("보강", "T V"), ("휴강 공지", "P"), ("강의평가", "T P H"), ("강의평가 기간", "T"), ("온라인 강의 출석 인정 기간", "T"),
        ("강의실 변경", "P"), ("폐강 기준 인원", "Nk"), ("폐강 과목 변경", "H V"), ("시험 일정 변경", "V"), ("과제 제출 기한", "T"),
        ("성적 반영 비율", "Np P"), ("수업 시간표 확인", "P H"), ("시험 시간표", "P T"), ("출석 체크 방식", "P"),
    ],
    "증명·행정": [
        ("재학증명서 발급", "T P H"), ("재학증명서", "D"), ("성적증명서 발급", "P H"), ("영문 성적증명서", "D"), ("졸업예정증명서", "T D"),
        ("졸업증명서", "D"), ("휴학증명서", "D"), ("학생증 재발급", "T P H"), ("학생증 발급", "T P H"), ("증명서 자동발급기", "L Th"),
        ("인터넷 증명 발급", "H V"), ("학적부 정정", "P H"), ("주소 변경", "P H"), ("개명 신청", "P H D"), ("학사 일정", "P"),
        ("교학팀 사무실", "L Th"), ("학적 변동 신청", "T P H"), ("증명서 발급 수수료", "Nm"), ("영문 이름 등록", "P H"), ("학번 조회", "P H"),
        ("학생지원팀", "L Th"), ("증명서 발급 소요 시간", "Ni"),
    ],
    "교류·비교과": [
        ("교환학생 지원", "T P H C"), ("교환학생", "C V"), ("교환학생 학점 인정", "V Nc"), ("학점교류 신청", "T P H V"), ("학점교류", "C V"),
        ("현장실습 학점 인정", "V Nc"), ("현장실습 신청", "T P H"), ("인턴십 학점 인정", "V Nc"), ("어학연수 프로그램", "T C V"),
        ("비교과 프로그램", "P"), ("비교과 마일리지", "P Nk"), ("봉사활동 시간 인정", "V Nk"), ("교직이수 신청", "T P H C"),
        ("교직이수", "C V"), ("학석사 연계과정 지원", "T P H C"), ("해외 봉사 프로그램", "T C V"), ("글로벌 프로그램 신청", "T P H"),
        ("학부 연구생 신청", "T P H C"), ("창업 동아리 지원", "T P H"), ("멘토링 프로그램 신청", "T P H"), ("교환학생 지원 서류", "D"),
    ],
    "캠퍼스": [
        ("중앙도서관", "L Th"), ("도서관 열람실 예약", "P H"), ("도서관 시험 기간 운영 시간", "Th P"), ("도서 대출 연장", "H V"),
        ("팔달관", "L"), ("성호관", "L"), ("율곡관", "L"), ("원천관", "L"), ("다산관", "L"), ("신학생회관", "L"), ("종합설계동", "L"),
        ("컴퓨터 실습실", "L Th V"), ("강의실 대여", "T P H V"), ("기숙사 입사 신청", "T P H"), ("기숙사 입사 신청 기간", "T"),
        ("기숙사 퇴사 신청", "T P H"), ("학생식당", "L Th"), ("학생식당 메뉴", "P"), ("셔틀버스 정류장", "L"),
        ("셔틀버스 배차 간격", "Ni"), ("동아리방", "L"), ("주차 등록", "T P H V"), ("보건소", "L Th"), ("체육관", "L Th"),
        ("우편물 수령", "L H"), ("분실물 센터", "L Th"), ("도서관 반납 기한", "T"),
    ],
}

# --------------------------------------------------------------------------- #
# frames by type (반말 / 해요체 / 합쇼체 / 부탁 mixed)
# --------------------------------------------------------------------------- #
FRAMES = {
    "T": [
        "{X은} 언제야?", "{X은} 언제부터야?", "{X은} 언제까지야?", "{X이} 언제부터예요?", "{X이} 언제까지인가요?",
        "{X} 언제부터 언제까지인지 알려 줘.", "{X} 일정 좀 알려 주세요.", "{X이} 이번 주인가요?", "{X은} 언제 시작해요?",
        "{X} 날짜가 언제인지 알 수 있을까요?", "{X} 기간이 지났으면 어떻게 해?", "{X} 마감이 오늘이야?",
        "{X은} 언제 끝나?", "{X} 시작일이 언제인지 알려 줄래?", "{X} 기간을 놓치면 어떻게 돼요?",
    ],
    "Th": [
        "{X은} 몇 시까지 해?", "{X은} 몇 시에 문 열어요?", "{X은} 주말에도 열어?", "{X} 운영 시간이 어떻게 돼요?",
        "{X은} 방학 때도 운영해요?", "{X은} 몇 시에 닫아?", "{X} 점심시간에도 하나요?", "{X은} 공휴일에도 하는 거야?",
    ],
    "P": [
        "{X은} 어디에서 해?", "{X은} 어디에서 확인해요?", "{X} 어디에서 볼 수 있어?", "{X} 확인하는 곳 좀 알려 줘.",
        "{X은} 어느 사이트에서 봐요?", "{X은} 포털 어디에 있어요?", "{X} 담당 부서가 어디예요?", "{X은} 어디에서 찾아볼 수 있나요?",
        "{X} 안내는 어디에 올라와요?", "{X} 어디에서 신청하는 거야?", "{X} 관련 공지는 어디에서 봐?",
    ],
    "L": [
        "{X은} 어디에 있어?", "{X} 가는 길 좀 알려 줘.", "{X은} 어느 쪽이에요?", "{X} 위치 좀 알려 주세요.", "{X은} 몇 층에 있어요?",
        "{X} 여기서 걸어서 얼마나 걸려?", "{X은} 정문에서 가까워요?", "{X} 근처에 뭐가 있어?", "{X은} 어느 건물이에요?",
    ],
    "H": [
        "{X은} 어떻게 하는 거야?", "{X은} 어떻게 해요?", "{X} 방법 좀 알려 주세요.", "{X} 절차가 어떻게 돼요?",
        "{X} 하려면 뭐부터 해야 돼?", "{X은} 어떤 순서로 진행돼요?", "{X} 어떻게 하는지 설명해 줄래?", "{X} 절차를 알고 싶어요.",
        "{X은} 온라인으로 하는 거야?", "{X은} 직접 가서 해야 하나요?", "{X} 처음인데 어떻게 시작해?",
    ],
    "C": [
        "{X} 조건이 뭐예요?", "{X} 자격이 어떻게 돼?", "{X} 하려면 평점이 얼마 이상이어야 해요?", "{X은} 몇 학년부터 가능해?",
        "{X} 요건이 어떻게 되나요?", "{X} 하려면 어떤 조건을 채워야 해?", "{X} 대상이 누구예요?", "{X은} 아무나 할 수 있는 거야?",
        "{X} 하려면 몇 학점 이상 들어야 하나요?", "{X} 기준이 뭔지 알려 줘.",
    ],
    "V": [
        "{X} 할 수 있나요?", "{X} 가능해?", "{X} 되는 거야?", "{X} 지금도 할 수 있어요?", "{X} 이번 학기에도 가능한가요?",
        "{X} 안 되면 다른 방법이 있어?", "{X} 휴학 중에도 돼요?", "{X} 한 번 더 할 수 있나요?", "{X} 기간 지나면 못 해?",
        "{X} 되는지 확인하고 싶어요.", "{X} 신입생도 할 수 있어?", "{X} 방학 중에도 되나요?",
    ],
    "D": [
        "{X} 발급받으려면 어떤 서류가 필요해?", "{X} 뗄 때 신분증이 있어야 하나요?", "{X} 인터넷으로도 발급돼?",
        "{X은} 영문으로도 뗄 수 있어요?", "{X} 발급에 시간이 얼마나 걸려요?", "{X} 제출 기한이 언제까지예요?",
        "{X} 어디에 제출하면 돼?", "{X} 사본으로 내도 되나요?", "{X은} 어디에서 발급받아?", "{X} 발급 수수료가 있어요?",
    ],
    "O": [
        "{X은} 꼭 들어야 해?", "{X은} 몇 학년 때 듣는 거예요?", "{X} 목록은 어디에서 봐?", "{X은} 이번 학기에 열려요?",
        "{X} 안 들으면 졸업 못 하나요?", "{X은} 어떤 과목이에요?", "{X은} 재수강할 수 있어?", "{X은} 몇 학점짜리예요?",
        "{X이} 뭔지 알려 줘.", "{X은} 계절학기에도 열리나요?",
    ],
    "Nc": ["{X은} 몇 학점이야?", "{X은} 최대 몇 학점까지예요?", "{X이} 몇 학점인지 알려 줘.", "{X은} 몇 학점까지 되나요?", "{X} 상한이 있나요?"],
    "Ng": ["{X은} 몇 점이야?", "{X이} 평점 얼마예요?", "{X은} 어느 정도예요?", "{X이} 얼마인지 알려 줘.", "{X은} 삼 점 영 이상이에요?"],
    "Np": ["{X은} 몇 퍼센트예요?", "{X이} 얼마나 돼?", "{X은} 과목마다 달라요?", "{X} 어디에서 확인해?"],
    "Nk": ["{X은} 몇 번까지야?", "{X은} 몇 명이에요?", "{X이} 얼마나 돼요?", "{X} 기준이 어떻게 돼?", "{X은} 어디에서 확인해?"],
    "Ns": ["{X은} 몇 학기까지야?", "{X이} 최대 몇 학기예요?", "{X은} 어떻게 계산해요?"],
    "Nm": ["{X은} 얼마야?", "{X이} 얼마예요?", "{X은} 얼마나 돼요?", "{X은} 어디에서 확인해?", "{X은} 카드로도 낼 수 있어?"],
    "Ni": ["{X은} 얼마나 돼?", "{X이} 어떻게 돼요?", "{X은} 몇 분이에요?", "{X} 알려 줄래?"],
}
LEADS = ["이번 학기에 ", "다음 학기 ", "신입생인데, ", "삼 학년인데, ", "졸업반인데, ", "편입생인데, ", "복학하고 나서 ", "처음이라 잘 모르는데, "]
LEAD_TYPES = set("T P H C V".split())        # lead-ins only before these frame types
TAILS = {"요?": " 궁금해요.", "?": " 알려 줘."}      # keep the register: 해요체 -> 궁금해요, 반말 -> 알려 줘


# --------------------------------------------------------------------------- #
def norm(s: str) -> str:
    return re.sub(r"[\s\.,\?!·]", "", s)


def bigrams(s: str) -> set:
    s = norm(s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def too_close(text: str, eval_bi: list, max_sim: float) -> bool:
    b = bigrams(text)
    return not b or any(len(b & e) / len(b | e) >= max_sim for e in eval_bi)


def read_eval(path):
    with open(path, encoding="utf-8") as f:
        return [r["text"] for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]


def generate(n: int, seed: int, max_sim: float, eval_path: str, per_term: int):
    rng = random.Random(seed)
    eval_texts = read_eval(eval_path) if os.path.exists(eval_path) else []
    eval_norm = {norm(t) for t in eval_texts}
    eval_bi = [bigrams(t) for t in eval_texts]
    cands = []                                   # (category, term, text)
    for cat, terms in TERMS.items():
        for term, types in terms:
            pool = [(t, fr) for t in types.split() for fr in FRAMES[t]]
            rng.shuffle(pool)
            for t, fr in pool[:per_term]:
                text = fill(fr, term)
                if t in LEAD_TYPES and rng.random() < 0.25:
                    text = rng.choice(LEADS) + text
                if text.endswith("?") and rng.random() < 0.08:
                    text += TAILS["요?" if text.endswith("요?") else "?"]
                cands.append((cat, term, text))
    seen, out = set(), []
    for cat, term, text in cands:
        k = norm(text)
        if k in seen or k in eval_norm or too_close(text, eval_bi, max_sim):
            continue
        seen.add(k)
        out.append((cat, term, text))
    rng.shuffle(out)
    quota, per_cat, picked = max(1, n // len(TERMS)), {}, []
    for cat, term, text in out:
        if per_cat.get(cat, 0) < quota:
            per_cat[cat] = per_cat.get(cat, 0) + 1
            picked.append((cat, term, text))
    picked.sort(key=lambda x: (list(TERMS).index(x[0]), x[1], x[2]))
    return picked, len(cands), len(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--per-term", type=int, default=14, help="frames sampled per term phrase")
    ap.add_argument("--max-sim", type=float, default=0.5, help="drop if char-bigram Jaccard with an eval sentence >= this")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--eval", default=EVAL_TSV)
    ap.add_argument("--out", default=OUT_TSV)
    args = ap.parse_args(argv)
    rows, n_cand, n_ok = generate(args.n, args.seed, args.max_sim, args.eval, args.per_term)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
        w.writerow(["id", "category", "terms", "text"])
        for i, (cat, term, text) in enumerate(rows):
            w.writerow([f"C{i + 1:04d}", cat, term, text])
    cats = {}
    for cat, _, _ in rows:
        cats[cat] = cats.get(cat, 0) + 1
    print(f"{len(rows)} sentences ({n_cand} candidates, {n_ok} after dedupe/eval filter) -> {args.out}")
    print(" ".join(f"{c}:{k}" for c, k in cats.items()))
    return rows


if __name__ == "__main__":
    main()
