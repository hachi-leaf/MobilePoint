"""Evaluate CPU feature matching on HPatches (550 pairs) or Oxford (40 pairs)."""

import json
from pathlib import Path

import numpy as np

from detect import SIZE, Detector, model_parser, read_image


# Fixed HPatches split: exclude i_leuven, v_bark, v_boat, v_bricks, v_graffiti
# (overlap with Oxford) and i_table (duplicate). Keep the original spellings.
HPATCHES = """
i_ajuntament i_autannes i_bologna i_books i_boutique i_bridger i_brooklyn i_castle
i_chestnuts i_contruction i_crownday i_crownnight i_dc i_dome i_duda i_fenis i_fog
i_fruits i_gonnenberg i_greenhouse i_greentea i_indiana i_kions i_ktirio i_kurhaus
i_lionday i_lionnight i_londonbridge i_melon i_miniature i_nescafe i_nijmegen
i_nuts i_objects i_parking i_partyfood i_pencils i_pinard i_pool i_porta i_resort
i_salon i_santuario i_school i_ski i_smurf i_steps i_tools i_toy i_troulos
i_veggies i_village i_whitebuilding i_yellowtent i_zion
v_abstract v_adam v_apprentices v_artisans v_astronautis v_azzola v_bees
v_beyus v_bip v_bird v_birdwoman v_blueprint v_busstop v_calder v_cartooncity
v_charing v_churchill v_circus v_coffeehouse v_colors v_courses v_dirtywall
v_dogman v_eastsouth v_feast v_fest v_gardens v_grace v_home v_laptop v_london
v_machines v_man v_maskedman v_pomegranate v_posters v_samples v_soldiers
v_strand v_sunseason v_tabletop v_talent v_tempera v_there v_underground
v_vitro v_wall v_wapping v_war v_weapons v_woman v_wormhole v_wounded v_yard v_yuri
""".split()
OXFORD = {
    "graf": "viewpoint", "wall": "viewpoint", "trees": "blur", "bikes": "blur",
    "bark": "zoom_rotation", "boat": "zoom_rotation", "leuven": "illumination", "ubc": "jpeg",
}


def inventory(root, dataset):
    """Require every named image and homography before running any inference."""
    if dataset == "hpatches":
        if (root / "hpatches-sequences-release").is_dir():
            root = root / "hpatches-sequences-release"
        groups = {s: "illumination" if s.startswith("i_") else "viewpoint" for s in HPATCHES}
    else:
        groups = OXFORD
    plan = []
    for scene, group in groups.items():
        folder = root / scene
        if dataset == "hpatches":
            image, matrix = "{}.ppm", "H_1_{}"
        else:
            image, matrix = ("img{}.pgm" if scene == "boat" else "img{}.ppm"), "H1to{}p"
        images = [folder / image.format(i) for i in range(1, 7)]
        matrices = [folder / matrix.format(i) for i in range(2, 7)]
        for path in images + matrices:
            if not path.is_file():
                raise FileNotFoundError(f"Incomplete {dataset} dataset: missing {path}")
        plan.append((scene, group, images, matrices))
    return plan


def extract(detector, path):
    image, (width, height) = read_image(path)
    sx, sy = SIZE[0] / width, SIZE[1] / height
    # Resize maps pixel centers, so the translation is nonzero when the scale changes.
    scale = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return detector(image), scale


def match(first, second, homography):
    """Count mutual cosine nearest neighbors and forward reprojection errors <= 3 px."""
    if not len(first.points_xy) or not len(second.points_xy):
        return 0, 0
    sim = first.descriptors @ second.descriptors.T
    best = sim.argmax(axis=1)
    src = np.flatnonzero(sim.argmax(axis=0)[best] == np.arange(len(best)))
    dst = best[src]
    # Use ground truth only after matching, never to filter candidate points.
    projected = np.c_[first.points_xy[src], np.ones(len(src))] @ homography.T
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = projected[:, :2] / projected[:, 2:]
    error = np.linalg.norm(xy - second.points_xy[dst], axis=1)
    return len(src), int((error <= 3).sum())


def evaluate(detector, plan):
    rows = []
    for scene, group, images, matrices in plan:
        first, scale1 = extract(detector, images[0])
        for i, matrix in enumerate(matrices, 2):
            second, scale2 = extract(detector, images[i - 1])
            h = scale2 @ np.loadtxt(matrix).reshape(3, 3) @ np.linalg.inv(scale1)
            if not np.isfinite(h).all() or np.linalg.matrix_rank(h) < 3:
                raise ValueError(f"Invalid homography: {matrix}")
            matches, correct = match(first, second, h)
            rows.append(dict(scene=scene, group=group, target=i, matches=matches, correct=correct))
    return rows


def summarize(rows):
    matches = sum(row["matches"] for row in rows)
    correct = sum(row["correct"] for row in rows)
    # Pool matches for precision, but count even empty pairs in the pair average.
    return dict(scenes=len({r["scene"] for r in rows}), pairs=len(rows), matches=matches, correct=correct,
                precision=correct / max(1, matches), correct_per_pair=correct / len(rows))


def main():
    parser = model_parser(__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Dataset root containing the scene directories")
    parser.add_argument("--dataset", choices=("hpatches", "oxford"), default="hpatches")
    parser.add_argument("--output", type=Path, help="Optional JSON file for overall, group and per-pair results")
    args = parser.parse_args()
    if args.output and args.output.resolve() == args.weights.resolve():
        parser.error("Choose a report path that will not overwrite the weights")
    plan = inventory(args.data, args.dataset)
    detector = Detector(args.weights, args.arch, args.threads)
    rows = evaluate(detector, plan)
    summary = summarize(rows)
    names = sorted({r["group"] for r in rows})
    groups = {name: summarize([r for r in rows if r["group"] == name]) for name in names}
    print(f"{'group':<16} {'pairs':>6} {'matches':>9} {'correct':>9} {'precision':>11} {'correct/pair':>14}")
    for name, s in {"all": summary, **groups}.items():
        print(f"{name:<16} {s['pairs']:>6} {s['matches']:>9} {s['correct']:>9} "
              f"{s['precision']:>11.2%} {s['correct_per_pair']:>14.2f}")
    if args.output:
        report = dict(dataset=args.dataset, weights=args.weights.name, summary=summary, by_group=groups, pairs=rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
