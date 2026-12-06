"""Run the three matched TSP1000 construction experiments on one GPU."""
import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import torch

from .construction_data import load_training, sha256
from .data import write_json
from .direct_decode import COURSE, ROTATION, SINGLE, SQUARE, VIEWS, DirectSolver
from .direct_lehd import DirectLEHD
from .direct_metrics import Cohort, benchmark, comparison, read_metrics
from .direct_pointer import DirectPointer
from .direct_sil import DirectSIL
from .direct_splits import lock_splits
from .direct_training import Training
from .evaluate import concorde_references, read_baseline
from .geometry import GeometrySIL
from .model import load_checkpoint


SEED = 3742027
LEHD = ("lehd-ce", "lehd-neighbors")
SIL = ("sil-ce", "sil-policy")
POINTER = ("pointer-mean", "pointer-regions")
ARMS = (*LEHD, *SIL, *POINTER)
ANCHORS = ("lehd-original", "sil-official", "sil-current")
DEV = ("dev-uniform", "dev-invit")
FINAL = ("public", "holdout-iridia", "holdout-invit")


class Experiment:
    def __init__(self, root, output, device="cuda", *, smoke=False):
        self.root = Path(root).resolve()
        self.output = Path(output).resolve()
        self.device = torch.device(device)
        self.smoke = smoke
        self.dataset = self.root / "datasets"
        self.weights = self.root / "checkpoints"
        self.train_data = self.dataset / "tsp-neural-direct/revised/revised.npz"
        self.splits = self.dataset / "tsp-neural-direct-next/splits-v2"
        self.sil = self.weights / "tsp-neural-v2/sil-tsp1000.pt"
        self.lehd = self.weights / "lehd/tsp100/checkpoint-150.pt"
        self.geometry = self.weights / "tsp-neural-direct/revised-labels/step-0500.pt"
        self.repo = self.root / "code/ttpl-d9687fc"
        self.public = self.dataset / "ttpl/data/TSP/test/MCTS_tsp1000_test_concorde.txt"
        self.course_public = self.root / "outputs/neural-tsp/lehd-ttpl/routes.jsonl"
        self.cohorts = {}

    def status(self, stage):
        print(stage, flush=True)
        write_json(self.output / "status.json", {"stage": stage, "time": time.time()})

    def model(self, variant, checkpoint=None):
        torch.manual_seed(SEED)
        if variant in ("lehd-original", *LEHD):
            model = DirectLEHD(self.repo, self.lehd, dynamic=variant == "lehd-neighbors")
        elif variant == "sil-current":
            model = GeometrySIL(self.sil, self.geometry)
        elif variant in ("sil-official", *SIL):
            model = DirectSIL(self.sil)
        elif variant in POINTER:
            model = DirectPointer(regions=16 if variant == "pointer-regions" else 0)
        else:
            raise ValueError(f"Unknown construction policy {variant}")
        if checkpoint:
            model.load_state_dict(load_checkpoint(checkpoint)["model"])
        return model.to(self.device)

    def solver(self, variant, checkpoint=None):
        model = self.model(variant, checkpoint)
        return DirectSolver(model.eval(), amp=not variant.startswith("lehd-"))

    def cohort(self, name):
        if name not in self.cohorts:
            if name == "public":
                cohort = Cohort.read(self.public)
            else:
                manifest = json.loads((self.splits / "splits.json").read_text())
                cohort = Cohort.read(self.splits / f"{name}.txt", manifest["splits"][name]["instances"],
                                     integer=name == "holdout-iridia")
            if self.smoke:
                take = [cohort.families.index(item) for item in sorted(set(cohort.families))]
                cohort = Cohort([cohort.keys[i] for i in take], cohort.points[take], cohort.references[take],
                                [cohort.families[i] for i in take], cohort.metric)
            self.cohorts[name] = cohort
        return self.cohorts[name]

    def evaluate(self, stage, item, name, mode, *, latency=False):
        label, checkpoint = item
        folder = self.output / stage / name / label
        target = folder / f"{mode}.jsonl"
        config = folder / f"{mode}.config.json"
        settings = dict(variant=label, mode=mode, checkpoint=sha256(checkpoint) if checkpoint else None,
                        ids=self.cohort(name).keys, latency=latency)
        if config.exists() and json.loads(config.read_text()) != settings:
            raise ValueError(f"Evaluation settings changed for {target}")
        folder.mkdir(parents=True, exist_ok=True)
        write_json(config, settings)
        if target.exists() and target.with_suffix(".json").exists():
            return read_metrics(target)
        print(f"evaluate {stage} {name} {label} {mode}", flush=True)
        canonical = None
        if name == "public" and label == "lehd-original" and mode == COURSE:
            canonical = {key: row["tour"] for key, row in read_baseline(self.course_public).items()}
        result = benchmark(self.solver(label, checkpoint), self.cohort(name), mode, target,
                           latency=latency, reference_tours=canonical)
        return result

    def verify_course(self):
        benchmark_rows = read_baseline(self.course_public)
        cohort = self.cohort("public")
        decoded = DirectSolver(self.model("lehd-original").eval(), view_batch=1024).solve_many(
            cohort.points, mode=COURSE
        )
        same = sum(row["tour"] == benchmark_rows[key]["tour"] for key, row in zip(cohort.keys, decoded))
        write_json(self.output / "course-parity.json", dict(matching=same, total=len(decoded)))
        if same != len(decoded):
            raise RuntimeError(f"Course LEHD route parity {same}/{len(decoded)}")

    def train(self):
        self.status("loading_teacher_data")
        data = load_training(self.train_data)
        source = {path.name: sha256(path) for path in sorted(Path(__file__).parent.glob("direct_*.py"))}
        contract = dict(teacher=sha256(self.train_data), lehd=sha256(self.lehd), sil=sha256(self.sil),
                        splits=sha256(self.splits / "splits.json"), source=source,
                        batch=64, microbatch=8, seed=SEED, smoke=self.smoke)
        existing = self.output / "schedule.json"
        if existing.exists():
            schedule = json.loads(existing.read_text())
            if contract != schedule["contract"]:
                raise ValueError("Cannot resume with different training inputs")
        else:
            self.status("probing_training_throughput")
            probes = {}
            for arm in ARMS:
                train = Training(self.model(arm), data, arm)
                probes[arm] = train.probe(updates=1 if self.smoke else 4)
                print(arm, probes[arm], flush=True)
                del train
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            rates = {key: value["seconds_per_update"] for key, value in probes.items()}
            planned = {
                "lehd": min(3000, int(.78 * 5 * 3600 / sum(rates[v] for v in LEHD))),
                "sil-warmup": min(1000, int(.78 * 2 * 3600 / rates["sil-ce"])),
                "sil": min(3000, int(.78 * 5 * 3600 / sum(rates[v] for v in SIL))),
                "pointer": min(30000, int(.78 * 4 * 3600 / sum(rates[v] for v in POINTER))),
            }
            targets = {stage: 2 if self.smoke else max(1, target) for stage, target in planned.items()}
            schedule = dict(probes=probes, targets=targets, contract=contract)
            write_json(existing, schedule)
        targets = schedule["targets"]
        weights = self.output / "weights"
        trained = {}

        def train_arm(arm, label, target, start=None):
            self.status(f"training_{label}")
            seed = SEED if start is None else SEED + 2
            train = Training(self.model(arm), data, arm, seed=seed)
            signature = dict(contract, arm=arm, seed=seed, target=target, start=sha256(start) if start else None)
            if start is not None:
                train.restore(load_checkpoint(start), restart=True)
            train.run(weights / label, target, signature)
            return weights / label / f"step-{target:06d}.pt"

        # Run A first, then the shared SIL start, and alternate the independent second phases.
        for arm in LEHD:
            trained[arm] = train_arm(arm, arm, targets["lehd"])
        warmup = train_arm("sil-ce", "sil-warmup", targets["sil-warmup"])
        trained["sil-ce"] = train_arm("sil-ce", "sil-ce", targets["sil"], start=warmup)
        trained["pointer-mean"] = train_arm("pointer-mean", "pointer-mean", targets["pointer"])
        trained["sil-policy"] = train_arm("sil-policy", "sil-policy", targets["sil"], start=warmup)
        trained["pointer-regions"] = train_arm("pointer-regions", "pointer-regions", targets["pointer"])
        return trained

    def select(self, trained):
        self.status("selecting_checkpoints_and_views")
        items = dict(trained, **{key: None for key in ANCHORS})
        course = [self.evaluate("dev", ("lehd-original", None), name, COURSE) for name in DEV]
        metrics = {}

        def test(label, mode, checkpoint=None):
            path = checkpoint if checkpoint is not None else items[label]
            key = (label, mode, str(path) if path else "initial")
            if key not in metrics:
                stage = "dev" if path is None else f"dev-{path.stem}"
                results = [self.evaluate(stage, (label, path), name, mode) for name in DEV]
                uniform, shifted = [comparison(rows, other) for rows, other in zip(results, course)]
                group_gaps = [row["gap"] for family, row in shifted.items() if family != "all"]
                metrics[key] = dict(uniform_gap=uniform["all"]["gap"], shifted_gap=float(np.mean(group_gaps)),
                                    shifted_wins=shifted["all"]["wins"], worst_gap=max(group_gaps),
                                    seconds=float(np.mean([row["seconds"] for rows in results for row in rows])))
            return metrics[key]

        def balanced(row):
            return (row["uniform_gap"] + row["shifted_gap"]) / 2

        representatives = []
        for pair in (LEHD, SIL, POINTER):
            terminal = [trained[label] for label in pair]
            midpoint = [p.with_name(f"step-{max(1, int(p.stem.split('-')[-1]) // 2):06d}.pt") for p in terminal]
            # Both arms advance to the same checkpoint to preserve the paired training budget.
            chosen = min((terminal, midpoint),
                         key=lambda paths: sum(balanced(test(label, SINGLE, path)) for label, path in zip(pair, paths)))
            items.update(zip(pair, chosen))
            representatives.append(min(pair, key=lambda label: (balanced(test(label, SINGLE)), label)))
        view_scores = {mode: float(np.mean([balanced(test(v, mode)) for v in representatives])) for mode in VIEWS}
        chosen_mode = min(VIEWS, key=lambda mode: (view_scores[mode], VIEWS.index(mode)))
        modes = (SINGLE, chosen_mode)
        baseline = [test("sil-current", mode) for mode in modes]
        candidates = []
        for label in ARMS:
            scores = [test(label, mode) for mode in modes]
            eligible = (all(s["uniform_gap"] <= b["uniform_gap"] + .05 for s, b in zip(scores, baseline))
                        and sum(s["shifted_gap"] for s in scores) < sum(b["shifted_gap"] for b in baseline)
                        and sum(s["shifted_wins"] for s in scores) >= sum(b["shifted_wins"] for b in baseline))
            candidates.append(dict(variant=label, checkpoint=str(items[label]), mode=chosen_mode,
                                   eligible=eligible, score=float(np.mean(list(map(balanced, scores)))),
                                   worst_gap=max(s["worst_gap"] for s in scores),
                                   seconds=float(np.mean([s["seconds"] for s in scores]))))
        allowed = [candidate for candidate in candidates if candidate["eligible"]]
        selected = (min(allowed, key=lambda row: (row["score"], row["worst_gap"], row["seconds"], row["variant"]))
                    if allowed else dict(variant="sil-current", checkpoint=None, mode=SQUARE))
        record = dict(selected=selected, view_mode=chosen_mode, view_scores=view_scores,
                      representatives=representatives, candidates=candidates,
                      checkpoints={label: str(items[label]) for label in ARMS},
                      development={f"{k[0]}/{k[1]}/{Path(k[2]).stem}": v for k, v in metrics.items()})
        write_json(self.output / "selection.json", record)
        return record

    def final(self, selection):
        self.status("evaluating_frozen_models")
        models = {name: Path(value) for name, value in selection["checkpoints"].items()}
        models.update({key: None for key in ANCHORS})
        mode = selection["view_mode"]
        report = {}
        for name in FINAL:
            cohort = self.cohort(name)
            concorde = (concorde_references(self.dataset / "maskco/tsp1000_concorde_23.11812.npz")
                        if name == "public" else None)
            formats = [(label, metric) for label in models for metric in (SINGLE, mode)]
            formats += [(label, COURSE) for label in ("lehd-original", *LEHD)]
            if mode != SQUARE:
                formats += [("sil-current", SQUARE), ("sil-official", SQUARE)]
            results = {(label, metric): self.evaluate("final", (label, models[label]), name, metric, latency=True)
                       for label, metric in formats}
            course = results["lehd-original", COURSE]
            options = dict(individual=cohort.metric == "EUC_2D", resamples=4000, concorde=concorde)

            def compare(first, second):
                return comparison(results[first], results[second], **options)

            compared = {f"{label}/{metric}": dict(
                score=comparison(rows, course, **options),
                timing=json.loads((self.output / "final" / name / label / f"{metric}.json").read_text()))
                for (label, metric), rows in results.items()}
            pairs = {}
            for left, right in (LEHD[::-1], SIL[::-1], POINTER[::-1],
                                ("lehd-ce", "lehd-original"), ("lehd-neighbors", "lehd-original"),
                                ("sil-ce", "sil-official")):
                for metric in (SINGLE, mode, COURSE):
                    first, second = (left, metric), (right, metric)
                    if first in results and second in results:
                        pairs[f"{left}/{metric} vs {right}/{metric}"] = compare(first, second)
            for label in models:
                pairs[f"{label}/{mode} vs {label}/{SINGLE}"] = compare((label, mode), (label, SINGLE))
                if label in ARMS:
                    for metric in (SINGLE, mode):
                        pairs[f"{label}/{metric} vs sil-current/{metric}"] = compare(
                            (label, metric), ("sil-current", metric))
            report[name] = dict(against_course_lehd=compared, paired=pairs)
            write_json(self.output / "comparison.json", dict(selection=selection, cohorts=report))

    def submit_example(self, selection):
        from .direct_submit import generate, verify
        from .evaluate import score_submission

        chosen = selection["selected"]
        checkpoint = Path(chosen["checkpoint"]) if chosen["checkpoint"] else None
        spec = (self.solver(chosen["variant"], checkpoint), chosen["variant"], chosen["mode"])
        output = self.output / "submission"
        routes = output / "example.routes.json"
        generate(*spec, [Path(__file__).resolve().parent.parent / "instances/example.tsp"], routes)
        verify(routes, spec)
        score_submission(routes, [444], output / "example.txt")

    def run(self):
        self.status("locking_data")
        lock_splits(self.root, self.splits)
        parity = self.output / "course-parity.json"
        record = json.loads(parity.read_text()) if parity.exists() else {"matching": -1, "total": 0}
        if record["matching"] != record["total"]:
            self.status("verifying_course_lehd")
            self.verify_course()
        trained = self.train()
        frozen = self.output / "selection.json"
        selection = json.loads(frozen.read_text()) if frozen.exists() else self.select(trained)
        if not self.smoke:
            self.final(selection)
        self.submit_example(selection)
        self.status("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/nfs1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        experiment = Experiment(args.root, args.output, args.device, smoke=args.smoke)
        try:
            experiment.run()
        except (Exception, KeyboardInterrupt) as error:
            status_file = args.output / "status.json"
            previous = json.loads(status_file.read_text()) if status_file.exists() else {}
            write_json(status_file, dict(stage="paused" if isinstance(error, KeyboardInterrupt) else "failed",
                                         during=previous.get("stage"), error=str(error),
                                         time=time.time()))
            raise


if __name__ == "__main__":
    main()
