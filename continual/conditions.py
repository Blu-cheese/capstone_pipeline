"""
Training-label conditions, i.e. tracks (RQ3_SPEC §2.2 with the Gate 1 amendments).

A track maps (frozen features, class index, draw seed) to the training rows and
their head labels. It is the ONLY place a run's training labels come from:
harness._track_train_data, regimes.resolve_feature_rows and run_all's joint
regimes all call train_rows().

    gold, teacher      Phase 4-7 tracks. Rows and order exactly as before
                       (every training row whose label is in the 17 classes).
    gold_I             gold labels on I
    teacher_I          teacher labels on I
    perm_I             teacher labels permuted within each gold class (drawn)
    rand_I             gold with exactly round(eps_I * |I|) rows flipped to a
                       uniform other class (drawn)
    gold_sub           gold on a uniform subset of the gold-track rows, size |I|
                       (drawn)

I = rows whose gold AND teacher labels are both in the 17 kept classes (710).

Replicates (Gate 1): replicate r runs with init seed = seed + 100r and, for the
drawn tracks only, draw seed = seed + 100r. Replicate 0 passes init_seed=None,
so it takes exactly the pre-RQ3 code path. KMeans memory selection stays on the
task-order seed (regimes.py), so it is not touched here.

Every draw is frozen to results/conditions/ before the sweep:
    {track}_{seed}.json          replicate 0, every RQ3 track
    {track}_{seed}_r{r}.json     replicates 1 and 2, drawn tracks only
and run_all refuses to start a run whose labels differ from the committed file.

    venv/bin/python -m continual.conditions           # write all files
    venv/bin/python -m continual.conditions --check   # verify them

Final packet (FINAL_PACKET_SPEC §2, Gate 2). More tracks, built here and nowhere else:

    tmix_n, umix_n     §2.1 tolerance curve on I (n = 71, 142, 213; umix also 355).
                       Draw d = s + 100r, streams default_rng((d, k)) (pre-Gate 1
                       amendment): umix orders rand_I(s, r)'s 282 flips with
                       (d, 1), umix_355 adds 73 flips from I minus F with (d, 2),
                       tmix orders the 282 teacher-error rows E with (d, 3)
    *_I_flash          §2.2 gold_I / teacher_I / perm_I / rand_I on I_flash (gold
                       and gemini-3.8-flash both in the 17), Flash labels from
                       results/conditions/teacher_rows_flash.json; perm and rand
                       drawn exactly as RQ3's, d = s + 100r
    relabel_S, fc_*    §2.3 on I: S = 71 positions of I, default_rng(s + 7), one S
                       per task order. fc tracks carry a forward-correction matrix
                       (correction_for); fc_oracle has no draw
    single_rand        §2.4: 282 rows with gold != other_family set to it, drawn
                       with default_rng((d, 4)), d = s + 100r (stream fixed at Gate 2)
    single_near        §2.4: the 282 rows with gold != other_family nearest its gold
                       prototype on I (cosine, subject+object block), ties by row id
    *_common           rows in both I and I_flash, with Flash-Lite / Flash / gold
                       labels (the teacher comparison on the same rows)
    Part B             §2.5: perm_I and rand_I with draw seeds 1001-1010 on split
                       1234's class index, files in results/conditions/partB/

    venv/bin/python -m continual.conditions --final         # write the packet's files
    venv/bin/python -m continual.conditions --final --check # verify them
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from continual import config
from preprocessing.dialogre_parser import DIALOGRE_RELATIONS

PHASE7_TRACKS = ("teacher", "gold")
RQ3_TRACKS = ("gold_I", "teacher_I", "perm_I", "rand_I", "gold_sub")
RQ3_DRAWN_TRACKS = ("perm_I", "rand_I", "gold_sub")
REPLICATES = (0, 1, 2)
REPLICATE_OFFSET = 100

# ---- final packet (FINAL_PACKET_SPEC §2)
TOL_LEVELS = (71, 142, 213)
TOL_TRACKS = (tuple(f"tmix_{n}" for n in TOL_LEVELS) + tuple(f"umix_{n}" for n in TOL_LEVELS)
              + ("umix_355",))
FLASH_TRACKS = ("gold_I_flash", "teacher_I_flash", "perm_I_flash", "rand_I_flash")
FC_TRACKS = ("relabel_S", "fc_S", "fc_S_relabel", "fc_oracle")
WORST_TRACKS = ("single_rand", "single_near")
COMMON_TRACKS = ("flashlite_common", "flash_common", "gold_common")
FINAL_TRACKS = TOL_TRACKS + FLASH_TRACKS + FC_TRACKS + WORST_TRACKS + COMMON_TRACKS
SEED_DRAWN_TRACKS = ("relabel_S", "fc_S", "fc_S_relabel")     # one S per task order
DRAWN_TRACKS = RQ3_DRAWN_TRACKS + TOL_TRACKS + ("perm_I_flash", "rand_I_flash", "single_rand")
CONDITION_TRACKS = RQ3_TRACKS + FINAL_TRACKS     # replicates, saved condition files
ALL_TRACKS = PHASE7_TRACKS + CONDITION_TRACKS
CL3 = ("joint", "joint_balanced", "replay")
JOINT2 = ("joint", "joint_balanced")
FINAL_REGIMES = {**{t: CL3 for t in TOL_TRACKS + FLASH_TRACKS + WORST_TRACKS},
                 **{t: JOINT2 for t in FC_TRACKS + COMMON_TRACKS}}
TOL_FLIPS = 282                 # the teacher's in-space errors on I; umix_355 adds 73
UMIX_TOP = 355                  # round(0.5 * 710)
S_SIZE, S_SEED_OFFSET, FC_SMOOTH = 71, 7, 0.1
BROAD_CLASS = "per:other_family"   # c*, §2.4
WORST_FLIPS = 282
ENTITY_SLICE = slice(384, 1152)    # = regimes.ENTITY_COLS (asserted in the tests)
PARTB_DRAWS = tuple(range(1001, 1011))
PARTB_TRACKS = ("teacher_I", "perm_I", "rand_I")
PARTB_SPLIT_SEED = 1234


def partb_init_seeds(d: int) -> Tuple[int, ...]:
    """§2.5 amendment: init = 20000 + 100 (d - 1000) + i, i = 1..5."""
    return tuple(20000 + 100 * (d - 1000) + i for i in range(1, 6))

# RQ3_SPEC §2.4: gold_sub runs joint and replay only.
RQ3_REGIMES = {t: ("joint", "joint_balanced", "naive", "replay") for t in RQ3_TRACKS}
RQ3_REGIMES["gold_sub"] = ("joint", "replay")


def conditions_dir() -> Path:
    return config.RESULTS_DIR / "conditions"


# ------------------------------------------------------------- seeds

def init_seed_for(seed: int, replicate: int) -> Optional[int]:
    """None for replicate 0 (the unchanged default path), else seed + 100r."""
    return None if replicate == 0 else seed + REPLICATE_OFFSET * replicate


def draw_seed_for(track: str, seed: int, replicate: int) -> Optional[int]:
    """seed + 100r for the drawn tracks, seed + 7 for the S tracks (one S per task
    order), None for tracks with no draw."""
    if track in SEED_DRAWN_TRACKS:
        return seed + S_SEED_OFFSET
    return seed + REPLICATE_OFFSET * replicate if track in DRAWN_TRACKS else None


def needs_draw(track: str) -> bool:
    return track in DRAWN_TRACKS or track in SEED_DRAWN_TRACKS


# ------------------------------------------------------------ labels

def _full_to_head(ci: Dict[str, int]) -> Dict[int, int]:
    return {DIALOGRE_RELATIONS.index(r): h for r, h in ci.items()}


def head_labels(y_full: np.ndarray, ci: Dict[str, int]) -> np.ndarray:
    """37-way labels -> head indices, -1 outside the kept classes."""
    f2h = _full_to_head(ci)
    return np.array([f2h.get(int(v), -1) for v in y_full], dtype=np.int64)


def intersection_rows(feats: Dict, ci: Dict[str, int]) -> np.ndarray:
    yt, yg = head_labels(feats["y_teacher"], ci), head_labels(feats["y_gold"], ci)
    return np.flatnonzero((yt >= 0) & (yg >= 0))


def train_rows(track: str, feats: Dict, ci: Dict[str, int],
               draw_seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    (feature-matrix row ids, head labels) for one track. Row ids ascending.

    For gold and teacher this is the pre-RQ3 computation verbatim (boolean
    filter on the track's own label, labels mapped to the head), so those
    tracks are bit-identical by construction - and by test.
    """
    if track not in ALL_TRACKS:
        raise ValueError(f"unknown track {track!r}")
    if needs_draw(track) != (draw_seed is not None):
        raise ValueError(f"{track}: draw_seed must be "
                         f"{'given' if needs_draw(track) else 'None'}")
    if track in FINAL_TRACKS:
        return final_rows(track, feats, ci, draw_seed)
    f2h = _full_to_head(ci)

    if track in PHASE7_TRACKS:
        y_full = feats["y_teacher"] if track == "teacher" else feats["y_gold"]
        keep = np.isin(y_full, list(f2h))
        rows = np.flatnonzero(keep)
        y = np.array([f2h[int(v)] for v in y_full[keep]], dtype=np.int64)
        return rows, y

    yt, yg = head_labels(feats["y_teacher"], ci), head_labels(feats["y_gold"], ci)
    I = np.flatnonzero((yt >= 0) & (yg >= 0))
    g, t = yg[I], yt[I]
    n_classes = len(ci)

    if track == "gold_I":
        return I, g.copy()
    if track == "teacher_I":
        return I, t.copy()

    rng = np.random.default_rng(draw_seed)
    if track == "perm_I":
        # Permute the teacher labels among the rows of each gold class: C[g][t]
        # and both marginals are kept exactly, only the row <-> wrong-label
        # pairing changes.
        y = t.copy()
        for c in range(n_classes):
            idx = np.flatnonzero(g == c)
            y[idx] = t[idx][rng.permutation(len(idx))]
        return I, y
    if track == "rand_I":
        # Exact flip count (not Bernoulli); a flipped row never keeps its gold.
        n_flip = int(round((1.0 - float((g == t).mean())) * len(I)))
        y = g.copy()
        for i in np.sort(rng.choice(len(I), size=n_flip, replace=False)):
            y[i] = rng.choice([c for c in range(n_classes) if c != g[i]])
        return I, y
    # gold_sub: uniform subset of the gold-track rows, size |I|, no teacher selection
    gold_rows = np.flatnonzero(yg >= 0)
    sub = np.sort(rng.choice(gold_rows, size=len(I), replace=False))
    return sub, yg[sub]


# ---------------------------------------------------- final packet tracks

def teacher_head(feats: Dict, ci: Dict[str, int], teacher: str = "flashlite") -> np.ndarray:
    """Head labels of a teacher on every feature row (-1 outside the 17 or unlabelled)."""
    if teacher == "flashlite":
        return head_labels(feats["y_teacher"], ci)
    from continual.teacher_labels import teacher_vector
    return head_labels(teacher_vector(teacher), ci)


def rowset(feats: Dict, ci: Dict[str, int], teacher: str = "flashlite"):
    """(I_T row ids, gold head labels, teacher head labels) for a teacher."""
    yg, yt = head_labels(feats["y_gold"], ci), teacher_head(feats, ci, teacher)
    I = np.flatnonzero((yt >= 0) & (yg >= 0))
    return I, yg[I], yt[I]


def perm_labels(g: np.ndarray, t: np.ndarray, draw_seed: int, n_classes: int) -> np.ndarray:
    """RQ3's perm_I construction on any (gold, teacher) pair (tests: = saved perm_I)."""
    rng = np.random.default_rng(draw_seed)
    y = t.copy()
    for c in range(n_classes):
        idx = np.flatnonzero(g == c)
        y[idx] = t[idx][rng.permutation(len(idx))]
    return y


def rand_labels(g: np.ndarray, t: np.ndarray, draw_seed: int, n_classes: int) -> np.ndarray:
    """RQ3's rand_I construction on any (gold, teacher) pair (tests: = saved rand_I)."""
    rng = np.random.default_rng(draw_seed)
    n_flip = int(round((1.0 - float((g == t).mean())) * len(g)))
    y = g.copy()
    for i in np.sort(rng.choice(len(g), size=n_flip, replace=False)):
        y[i] = rng.choice([c for c in range(n_classes) if c != g[i]])
    return y


def mix_labels(kind: str, n: int, feats: Dict, ci: Dict[str, int], d: int) -> np.ndarray:
    """
    §2.1 (pre-Gate 1 amendment). Labels on I with n noisy rows, nested in n for a
    fixed d. kind 'tmix': teacher labels on the first n of E (teacher != gold),
    ordered by default_rng((d, 3)). kind 'umix': rand_I(d)'s labels on the first n
    of its flipped rows F, ordered by default_rng((d, 1)); n = 355 is rand_I plus
    73 more uniform flips from I minus F, default_rng((d, 2)), ascending row order.
    n = 282 gives teacher_I (tmix) and rand_I (umix) exactly.
    """
    I, g, t = rowset(feats, ci)
    if kind == "tmix":
        if not 0 <= n <= TOL_FLIPS:
            raise ValueError(n)
        E = np.flatnonzero(t != g)
        assert len(E) == TOL_FLIPS
        order = E[np.random.default_rng((d, 3)).permutation(len(E))]
        y = g.copy()
        y[order[:n]] = t[order[:n]]
        return y
    if kind != "umix":
        raise ValueError(kind)
    _, yr = train_rows("rand_I", feats, ci, d)              # RQ3's own code path
    F = np.flatnonzero(yr != g)
    assert len(F) == TOL_FLIPS
    if n <= TOL_FLIPS:
        order = F[np.random.default_rng((d, 1)).permutation(len(F))]
        y = g.copy()
        y[order[:n]] = yr[order[:n]]
        return y
    if n != UMIX_TOP:
        raise ValueError(n)
    rng = np.random.default_rng((d, 2))
    rest = np.setdiff1d(np.arange(len(I)), F)
    y = yr.copy()
    for i in np.sort(rng.choice(rest, size=n - len(F), replace=False)):
        y[i] = rng.choice([c for c in range(len(ci)) if c != g[i]])
    return y


def s_positions(n_rows: int, draw_seed: int) -> np.ndarray:
    """§2.3: S = 71 positions of I, default_rng(task order seed + 7), ascending."""
    return np.sort(np.random.default_rng(draw_seed).choice(n_rows, size=S_SIZE, replace=False))


def transition_matrix(g: np.ndarray, t: np.ndarray, n_classes: int) -> np.ndarray:
    """T[g][t] = (C[g][t] + 0.1) / (sum_t C[g][t] + 1.7); identity row for an absent gold class."""
    C = np.zeros((n_classes, n_classes), dtype=np.float64)
    np.add.at(C, (g, t), 1.0)
    T = np.eye(n_classes, dtype=np.float64)
    for c in range(n_classes):
        if C[c].sum() > 0:
            T[c] = (C[c] + FC_SMOOTH) / (C[c].sum() + FC_SMOOTH * n_classes)
    return T


def correction_for(track: str, feats: Dict, ci: Dict[str, int],
                   draw_seed: Optional[int]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    (matrices [m, 17, 17], matrix id per training row) for the fc tracks, None for
    every other track. fc_S: T-hat from S on every row. fc_S_relabel: identity on the
    S rows (they carry gold labels), T-hat elsewhere (pre-Gate 1 amendment).
    fc_oracle: T* from all 710 rows.
    """
    if track not in ("fc_S", "fc_S_relabel", "fc_oracle"):
        return None
    I, g, t = rowset(feats, ci)
    n = len(ci)
    if track == "fc_oracle":
        return transition_matrix(g, t, n)[None], np.zeros(len(I), dtype=np.int64)
    S = s_positions(len(I), draw_seed)
    T_hat = transition_matrix(g[S], t[S], n)
    if track == "fc_S":
        return T_hat[None], np.zeros(len(I), dtype=np.int64)
    ids = np.zeros(len(I), dtype=np.int64)
    ids[S] = 1
    return np.stack([T_hat, np.eye(n)]), ids


def near_order(feats: Dict, ci: Dict[str, int]) -> np.ndarray:
    """Positions in I with gold != c*, nearest c*'s gold prototype first (ties by row id)."""
    I, g, _ = rowset(feats, ci)
    c = ci[BROAD_CLASS]
    Z = feats["X"][I][:, ENTITY_SLICE].astype(np.float64)
    proto = Z[g == c].mean(axis=0)
    cos = (Z @ proto) / (np.linalg.norm(Z, axis=1) * np.linalg.norm(proto))
    P = np.flatnonzero(g != c)
    return P[np.lexsort((I[P], -cos[P]))]


def final_rows(track: str, feats: Dict, ci: Dict[str, int],
               draw_seed: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
    n = len(ci)
    if track in TOL_TRACKS:
        kind, level = track.split("_")
        I, _, _ = rowset(feats, ci)
        return I, mix_labels(kind, int(level), feats, ci, draw_seed)
    if track in FLASH_TRACKS:
        I, g, t = rowset(feats, ci, "flash")
        y = {"gold_I_flash": lambda: g.copy(), "teacher_I_flash": lambda: t.copy(),
             "perm_I_flash": lambda: perm_labels(g, t, draw_seed, n),
             "rand_I_flash": lambda: rand_labels(g, t, draw_seed, n)}[track]()
        return I, y
    if track in FC_TRACKS:
        I, g, t = rowset(feats, ci)
        y = t.copy()
        if track in ("relabel_S", "fc_S_relabel"):
            S = s_positions(len(I), draw_seed)
            y[S] = g[S]
        return I, y
    if track in WORST_TRACKS:
        I, g, _ = rowset(feats, ci)
        c = ci[BROAD_CLASS]
        if track == "single_rand":
            P = np.flatnonzero(g != c)
            sel = np.random.default_rng((draw_seed, 4)).choice(P, size=WORST_FLIPS, replace=False)
        else:
            sel = near_order(feats, ci)[:WORST_FLIPS]
        y = g.copy()
        y[sel] = c
        return I, y
    if track in COMMON_TRACKS:
        yg = head_labels(feats["y_gold"], ci)
        lite, fl = teacher_head(feats, ci), teacher_head(feats, ci, "flash")
        rows = np.flatnonzero((yg >= 0) & (lite >= 0) & (fl >= 0))
        src = {"flashlite_common": lite, "flash_common": fl, "gold_common": yg}[track]
        return rows, src[rows].copy()
    raise ValueError(track)


# ------------------------------------------------------- saved draws

def condition_path(track: str, seed: int, replicate: int) -> Path:
    if replicate and track not in DRAWN_TRACKS:
        replicate = 0       # no draw: every replicate uses the replicate-0 labels
    name = f"{track}_{seed}.json" if replicate == 0 else f"{track}_{seed}_r{replicate}.json"
    return conditions_dir() / name


def _sha(rows: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(rows, dtype=np.int64).tobytes())
    h.update(np.asarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def condition_payload(track: str, seed: int, replicate: int, feats: Dict,
                      ci: Dict[str, int], draw: Optional[int] = None) -> Dict:
    """draw overrides draw_seed_for (Part B passes its own draw seeds)."""
    draw = draw_seed_for(track, seed, replicate) if draw is None else draw
    rows, y = train_rows(track, feats, ci, draw)
    gold = head_labels(feats["y_gold"], ci)[rows]
    teacher = head_labels(feats["y_teacher"], ci)[rows]
    payload = {
        "track": track, "seed": seed, "replicate": replicate if track in DRAWN_TRACKS else 0,
        "draw_seed": draw, "n_rows": int(len(rows)),
        "n_differ_from_gold": int((y != gold).sum()),
        "noise_rate_vs_gold": round(float((y != gold).mean()), 6),
        "head_order": sorted(ci, key=ci.get),
        "sha256_rows_labels": _sha(rows, y),
        "row_ids": [int(r) for r in rows],
        "labels": [int(v) for v in y],
        "gold": [int(v) for v in gold],          # -1 = gold outside the 17 (never on I)
        "teacher": [int(v) for v in teacher],    # -1 = teacher outside the 17
    }
    if track in FINAL_TRACKS:
        payload["spec"] = "FINAL_PACKET_SPEC"
    if track in FLASH_TRACKS + COMMON_TRACKS:
        payload["teacher_flash"] = [int(v) for v in teacher_head(feats, ci, "flash")[rows]]
    if track in SEED_DRAWN_TRACKS:
        payload["S_row_ids"] = [int(rows[i]) for i in s_positions(len(rows), draw)]
    corr = correction_for(track, feats, ci, draw)
    if corr is not None:
        payload["correction"] = {"matrices": corr[0].tolist(),
                                 "row_matrix": [int(v) for v in corr[1]]}
    return payload


def all_condition_keys():
    """(track, seed, replicate) for every file that must exist."""
    for seed in config.SEEDS:
        for track in RQ3_TRACKS:
            for r in (REPLICATES if track in DRAWN_TRACKS else (0,)):
                yield track, seed, r


def final_condition_keys():
    """(track, seed, replicate) for the final packet's files (one per draw)."""
    for seed in config.SEEDS:
        for track in FINAL_TRACKS:
            for r in (REPLICATES if track in DRAWN_TRACKS else (0,)):
                yield track, seed, r


def partb_path(track: str, d: int) -> Path:
    return conditions_dir() / "partB" / f"{track}_d{d}.json"


def partb_keys():
    """(track, draw) for Part B's drawn files; teacher_I has no draw (its RQ3 file)."""
    for track in ("perm_I", "rand_I"):
        for d in PARTB_DRAWS:
            yield track, d


def check_saved_partb(track: str, d: int, rows: np.ndarray, y: np.ndarray,
                      require_committed: bool = False) -> None:
    path = partb_path(track, d)
    if not path.exists():
        raise RuntimeError(f"{path} missing - run `python -m continual.conditions --final`")
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["row_ids"] != [int(r) for r in rows] or saved["labels"] != [int(v) for v in y]:
        raise RuntimeError(f"{path} does not match the labels built for this run")
    if require_committed:
        _require_committed(path)


def _require_committed(path: Path) -> None:
    repo = Path(__file__).resolve().parent.parent
    rel = path.resolve().relative_to(repo)
    ok = subprocess.run(["git", "ls-files", "--error-unmatch", str(rel)], cwd=repo,
                        capture_output=True).returncode == 0
    if not ok:
        raise RuntimeError(f"{path} is not committed")


def check_saved_correction(track: str, seed: int, corr) -> None:
    """The fc tracks' matrices must equal the saved ones (float64 lists, exact)."""
    saved = load_condition(track, seed, 0).get("correction")
    if corr is None or saved is None:
        if corr is not None or saved is not None:
            raise RuntimeError(f"{track}/{seed}: correction present on one side only")
        return
    if saved["matrices"] != corr[0].tolist() or saved["row_matrix"] != [int(v) for v in corr[1]]:
        raise RuntimeError(f"{track}/{seed}: correction matrices differ from the saved file")


def write_conditions(feats: Dict, ci_of_seed) -> int:
    conditions_dir().mkdir(parents=True, exist_ok=True)
    n = 0
    for track, seed, r in all_condition_keys():
        p = condition_payload(track, seed, r, feats, ci_of_seed(seed))
        condition_path(track, seed, r).write_text(json.dumps(p) + "\n", encoding="utf-8")
        n += 1
    return n


def load_condition(track: str, seed: int, replicate: int) -> Dict:
    return json.loads(condition_path(track, seed, replicate).read_text(encoding="utf-8"))


def check_saved(track: str, seed: int, replicate: int, rows: np.ndarray,
                y: np.ndarray, require_committed: bool = False) -> None:
    """Raise unless the saved file exists, matches (rows, y) and, if asked, is committed."""
    path = condition_path(track, seed, replicate)
    if not path.exists():
        raise RuntimeError(f"{path} missing - run `python -m continual.conditions`")
    saved = load_condition(track, seed, replicate)
    if saved["row_ids"] != [int(r) for r in rows] or saved["labels"] != [int(v) for v in y]:
        raise RuntimeError(f"{path} does not match the labels built for this run")
    if require_committed:
        _require_committed(path)


def write_final(feats: Dict, ci_of_seed) -> int:
    conditions_dir().mkdir(parents=True, exist_ok=True)
    (conditions_dir() / "partB").mkdir(parents=True, exist_ok=True)
    n = 0
    for track, seed, r in final_condition_keys():
        p = condition_payload(track, seed, r, feats, ci_of_seed(seed))
        condition_path(track, seed, r).write_text(json.dumps(p) + "\n", encoding="utf-8")
        n += 1
    ci = ci_of_seed(PARTB_SPLIT_SEED)
    for track, d in partb_keys():
        p = condition_payload(track, PARTB_SPLIT_SEED, 0, feats, ci, draw=d)
        p["part"] = "B"
        partb_path(track, d).write_text(json.dumps(p) + "\n", encoding="utf-8")
        n += 1
    return n


def check_final(feats: Dict, ci_of_seed) -> None:
    for track, seed, r in final_condition_keys():
        ci = ci_of_seed(seed)
        draw = draw_seed_for(track, seed, r)
        rows, y = train_rows(track, feats, ci, draw)
        check_saved(track, seed, r, rows, y)
        check_saved_correction(track, seed, correction_for(track, feats, ci, draw))
    ci = ci_of_seed(PARTB_SPLIT_SEED)
    for track, d in partb_keys():
        rows, y = train_rows(track, feats, ci, d)
        check_saved_partb(track, d, rows, y)


def main():
    from continual.features import build_features
    from continual.task_split import load_split, class_index
    ap = argparse.ArgumentParser(description="Freeze RQ3 label conditions to disk")
    ap.add_argument("--check", action="store_true", help="verify instead of writing")
    ap.add_argument("--final", action="store_true", help="the final packet's files")
    args = ap.parse_args()
    feats = build_features(config.CORPUS)
    ci_of_seed = lambda s: class_index(load_split(s))
    if args.final:
        if args.check:
            check_final(feats, ci_of_seed)
            print("all final-packet condition files match")
            return
        n = write_final(feats, ci_of_seed)
        print(f"wrote {n} final-packet files to {conditions_dir()}")
        return
    if args.check:
        for track, seed, r in all_condition_keys():
            rows, y = train_rows(track, feats, ci_of_seed(seed), draw_seed_for(track, seed, r))
            check_saved(track, seed, r, rows, y)
        print("all condition files match")
        return
    n = write_conditions(feats, ci_of_seed)
    print(f"wrote {n} files to {conditions_dir()}")
    for track, seed, r in all_condition_keys():
        p = load_condition(track, seed, r)
        print(f"  {track:9s} seed {seed:4d} r{r}  rows {p['n_rows']:4d}  "
              f"noise {p['noise_rate_vs_gold']:.4f}  sha {p['sha256_rows_labels']}")


if __name__ == "__main__":
    main()
