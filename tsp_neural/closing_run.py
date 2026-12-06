"""Train, select, certify, and benchmark alternative thousand-city TSP constructors."""
import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import torch

from .closing_decode import ClosingSolver
from .closing_splits import lock_splits
from .construction_data import load_training, sha256
from .data import write_json
from .direct_decode import COURSE, SINGLE, SQUARE
from .direct_metrics import Cohort, benchmark, comparison, read_metrics
from .direct_run import Experiment as DirectExperiment
from .ending import EndingModel, train_ending
from .evaluate import concorde_references, read_baseline
from .fragment import FragmentModel
from .model import load_checkpoint
from .solver import synchronize
from .train import save_checkpoint


SEED = 3742028
MODES = (SINGLE, SQUARE)
DEV = ("dev-uniform", "dev-invit")
FINAL = ("public", "holdout-iridia", "holdout-invit")
A1 = ("a1-anchor-nearest", "a1-anchor-learned")
A2 = ("a2-right", "a2-alternate", "a2-learned")
BASELINES = ("course-native", "lehd-original", "sil-current", "b-shortest")


def record_step(path):
    return int(path.stem.rsplit("-", 1)[-1])


class ClosingExperiment(DirectExperiment):
    def __init__(self, root, output, device="cuda", *, smoke=False):
        super().__init__(root, output, device, smoke=smoke)
        self.splits = self.dataset / "tsp-neural-closing/splits"

    def solver(self, variant, checkpoint=None):
        torch.manual_seed(SEED)
        if variant in ("course-native", "lehd-original", "sil-current"):
            base = super().solver("lehd-original" if variant == "course-native" else variant)
            if variant == "course-native":
                base.view_batch = 1024
            return ClosingSolver(baseline=base)
        if variant in (*A1, *A2):
            model = EndingModel(self.repo, self.lehd, variant)
            if checkpoint is not None:
                model.load_heads(checkpoint)
            return ClosingSolver(model.to(self.device).eval(), view_batch=64)
        if variant in ("b-shortest", "b-learned"):
            model = FragmentModel()
            if checkpoint:
                model.load_state_dict(load_checkpoint(checkpoint)["model"])
            return ClosingSolver(model.to(self.device).eval(), shortest=variant == "b-shortest", view_batch=8)
        raise ValueError(f"Unknown constructor {variant}")

    def evaluate(self, stage, item, name, mode, *, latency=False):
        label, checkpoint = item
        cohort = self.cohort(name)
        folder = self.output / stage / name / label
        target = folder / f"{mode}.jsonl"
        config = folder / f"{mode}.config.json"
        batch = 128 if label == "course-native" and name == "public" else 8
        settings = dict(variant=label, mode=mode, checkpoint=sha256(checkpoint) if checkpoint else None,
                        ids=cohort.keys, batch=batch, latency=latency)
        folder.mkdir(parents=True, exist_ok=True)
        if config.exists() and json.loads(config.read_text()) != settings:
            raise ValueError(f"Evaluation arguments changed for {target}")
        write_json(config, settings)
        if target.exists() and target.with_suffix(".json").exists():
            return read_metrics(target)
        print(f"evaluate {stage} {name} {label} {mode}", flush=True)
        solver = self.solver(label, checkpoint)
        reference = None
        if label == "course-native" and name == "public" and not self.smoke:
            reference = {key: row["tour"] for key, row in read_baseline(self.course_public).items()}
        return benchmark(solver, cohort, mode, target, batch=batch, latency=latency, latency_trials=8,
                         reference_tours=reference)

    def preflight(self):
        self.status("verifying_baselines")
        public = self.cohort("public")
        old = read_baseline(self.course_public)
        route = self.solver("course-native").solve_many(public.points, mode=COURSE)
        matching = sum(row["tour"] == old[key]["tour"] for key, row in zip(public.keys, route))
        if matching != len(route):
            raise ValueError(f"Course baseline parity failed: {matching}/{len(route)}")
        write_json(self.output / "course-parity.json", {"matching": matching, "total": len(route)})
        data = self.cohort("dev-uniform").points[:1]
        measurements = {}
        for variant in ("a1-anchor-learned", "a2-learned", "b-learned", "b-shortest"):
            solver = self.solver(variant)
            measurements[variant] = {mode: solver.solve_many(data, mode=mode)[0]["seconds"] for mode in MODES}
        write_json(self.output / "construction-timings.json", measurements)
        print(measurements, flush=True)

    def train_fragment(self, data, contract):
        self.status("training_fragments")
        points, teachers = data
        output = self.output / "weights/fragments"
        output.mkdir(parents=True, exist_ok=True)
        latest = output / "latest.pt"
        torch.manual_seed(SEED)
        model = FragmentModel().to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        rng = np.random.default_rng(SEED)
        reached = 0
        used = 0.0
        limit = 8 * 3600
        if latest.exists():
            state = load_checkpoint(latest)
            if state["contract"] != contract:
                raise ValueError("Cannot resume fragment training with changed inputs")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            rng.bit_generator.state = state["rng"]
            reached, used = state["step"], state["seconds"]

        def save(path, step, elapsed):
            save_checkpoint(path, model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                            rng=rng.bit_generator.state, seconds=elapsed, contract=contract)

        start = time.monotonic()
        target = 3 if self.smoke else 10000
        batch = 2 if self.smoke else 8
        for step in range(reached + 1, target + 1):
            if used >= limit:
                break
            rng_indices = np.r_[rng.integers(0, 16000, batch // 2), rng.integers(16000, len(points), batch // 2)]
            # All training phases, including the last few inter-fragment joins, are sampled explicitly.
            bands = ((2, 33), (33, 334), (334, 1001))
            low, high = bands[(step - 1) % len(bands)]
            count = int(rng.integers(low, high))
            optimizer.zero_grad(set_to_none=True)
            loss = model.teacher_loss(points[rng_indices], teachers[rng_indices], rng=rng, components=count)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            elapsed = used + time.monotonic() - start
            milestone = step in (1, 500, 1500, 5000, target) or elapsed >= limit
            if milestone or step % 100 == 0:
                synchronize(self.device)
                if milestone:
                    save(output / f"step-{step:06d}.pt", step, elapsed)
                save(latest, step, elapsed)
                print(dict(variant="b-learned", step=step, target=target, seconds=elapsed,
                           teacher_forests=step * batch, components=count,
                           loss=loss.item(), **model.last_training), flush=True)
            if elapsed >= limit:
                break
        return sorted(output.glob("step-*.pt"))

    def train_all(self, data, contract):
        results = {}
        self.status("training_return_anchor")
        seed = SEED
        torch.manual_seed(seed)
        model = EndingModel(self.repo, self.lehd, A1[1]).to(self.device)
        checkpoints = train_ending(model, data, self.output / "weights/anchor",
                                   steps=2 if self.smoke else 1500, seed=seed, time_limit=5 * 3600)
        for variant in A1:
            results[variant] = list(checkpoints.values())
        del model
        results["b-learned"] = self.train_fragment(data, contract)
        self.status("training_bidirectional")
        torch.manual_seed(seed)
        model = EndingModel(self.repo, self.lehd, A2[-1]).to(self.device)
        checkpoints = train_ending(model, data, self.output / "weights/bidirectional",
                                   steps=2 if self.smoke else 500, seed=seed,
                                   gate_states=4 if self.smoke else 128, time_limit=3 * 3600)
        # Every comparison of end selection uses the same city-scoring weights.
        shared = checkpoints[max(checkpoints)]
        results.update({variant: [shared] for variant in A2})
        return {name: paths[-1:] for name, paths in results.items()} if self.smoke else results

    def select(self, trained):
        self.status("selecting_on_development")
        course = [self.evaluate("dev", ("course-native", None), name, COURSE) for name in DEV]
        metrics = {}

        def score(variant, checkpoint, mode):
            stage = "dev" if checkpoint is None else f"dev-{checkpoint.stem}"
            key = f"{variant}/{checkpoint.stem if checkpoint else 'initial'}/{mode}"
            if key not in metrics:
                rows = [self.evaluate(stage, (variant, checkpoint), name, mode) for name in DEV]
                u, s = [comparison(batch, base) for batch, base in zip(rows, course)]
                subgroup_gaps = [value["gap"] for family, value in s.items() if family != "all"]
                metrics[key] = dict(uniform_gap=u["all"]["gap"], nonuniform_gap=float(np.mean(subgroup_gaps)),
                                    nonuniform_wins=s["all"]["wins"], worst_gap=max(subgroup_gaps))
            return metrics[key]

        baseline = [score("sil-current", None, mode) for mode in MODES]
        for mode in MODES:
            score("b-shortest", None, mode)
        candidates = []
        for variant, checkpoints in {"lehd-original": [None], **trained}.items():
            for checkpoint in checkpoints:
                evaluations = [score(variant, checkpoint, mode) for mode in MODES]
                eligible = (all(x["uniform_gap"] <= b["uniform_gap"] + .05 for x, b in zip(evaluations, baseline))
                            and sum(x["nonuniform_gap"] for x in evaluations) < sum(b["nonuniform_gap"] for b in baseline)
                            and sum(x["nonuniform_wins"] for x in evaluations) >= sum(b["nonuniform_wins"] for b in baseline))
                value = float(np.mean([.5 * (x["uniform_gap"] + x["nonuniform_gap"]) for x in evaluations]))
                candidates.append(dict(variant=variant, checkpoint=str(checkpoint) if checkpoint else None,
                                       mode=SQUARE, eligible=eligible, score=value,
                                       worst_gap=max(x["worst_gap"] for x in evaluations),
                                       step=record_step(checkpoint) if checkpoint else 0))

        def rank(candidate):
            return candidate["score"], candidate["worst_gap"], candidate["step"], candidate["variant"]

        qualified = [c for c in candidates if c["eligible"]]
        selected = (min(qualified, key=rank) if qualified else
                    dict(variant="sil-current", mode=SQUARE, checkpoint=None))
        frozen = {name: min((r for r in candidates if r["variant"] == name), key=rank)["checkpoint"]
                  for name in trained}
        # Keep a matched A1 checkpoint for the nearest-vs-learned comparison.
        if selected["variant"] in A1:
            pair = selected["checkpoint"]
        else:
            checkpoints = {c["checkpoint"] for c in candidates if c["variant"] == A1[0]}
            pair = min(checkpoints,
                       key=lambda path: (sum(c["score"] for c in candidates
                                             if c["variant"] in A1 and c["checkpoint"] == path), path))
        frozen.update({name: pair for name in A1})
        hashes = {path: sha256(Path(path)) for path in set(frozen.values()) if path is not None}
        record = dict(selected=selected, view_mode=SQUARE, checkpoints=frozen, checkpoint_sha256=hashes,
                      development=metrics, candidates=candidates)
        write_json(self.output / "selection.json", record)
        return record

    def final(self, selection):
        self.status("evaluating_frozen_models")
        for path, digest in selection["checkpoint_sha256"].items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"Frozen weights changed: {path}")
        variants = {name: Path(path) if path else None for name, path in selection["checkpoints"].items()}
        variants.update({name: None for name in BASELINES if name != "course-native"})
        report = {}
        for name in FINAL:
            course = self.evaluate("final", ("course-native", None), name, COURSE, latency=True)
            evaluated = {(variant, mode): self.evaluate("final", (variant, path), name, mode, latency=True)
                         for variant, path in variants.items() for mode in MODES}
            evaluated["course-native", COURSE] = course
            concorde = (concorde_references(self.dataset / "maskco/tsp1000_concorde_23.11812.npz")
                        if name == "public" else None)
            opts = dict(individual=name == "holdout-iridia", resamples=4000, concorde=concorde)
            analyses = {}
            for (variant, mode), rows in evaluated.items():
                timing = self.output / "final" / name / variant / f"{mode}.json"
                record = dict(against_course=comparison(rows, course, **opts), timing=json.loads(timing.read_text()),
                              diagnostics=diagnostic_summary(rows))
                if mode in MODES:
                    record["against_original_lehd"] = comparison(rows, evaluated["lehd-original", mode], **opts)
                analyses[f"{variant}/{mode}"] = record
            paired = {}
            for first, second in ((A1[1], A1[0]), (A2[1], A2[0]), (A2[2], A2[1]),
                                  ("b-learned", "b-shortest")):
                for mode in MODES:
                    paired[f"{first} vs {second}/{mode}"] = comparison(
                        evaluated[first, mode], evaluated[second, mode], **opts)
            report[name] = dict(results=analyses, paired=paired)
            write_json(self.output / "comparison.json", dict(selection=selection, cohorts=report))

    def run(self):
        self.status("locking_data")
        lock_splits(self.root, self.splits)
        files = [self.train_data, self.lehd, self.sil, self.geometry, self.splits / "splits.json",
                 *sorted(Path(__file__).parent.glob("closing_*.py")),
                 *(Path(__file__).parent / name for name in ("ending.py", "fragment.py"))]
        contract = dict(inputs={str(p): sha256(p) for p in files}, seed=SEED, smoke=self.smoke)
        recorded = self.output / "experiment.json"
        if recorded.exists() and json.loads(recorded.read_text()) != contract:
            raise ValueError("This experiment is locked to a different implementation or dataset")
        write_json(recorded, contract)
        if not (self.output / "construction-timings.json").exists():
            self.preflight()
        path = self.output / "selection.json"
        if path.exists():
            selection = json.loads(path.read_text())
        else:
            trained = self.train_all(load_training(self.train_data), contract)
            selection = self.select(trained)
        if not self.smoke:
            self.final(selection)
        from .closing_submit import submit_example

        submit_example(self, selection)
        self.status("complete")


def diagnostic_summary(rows):
    names = ("return_edge", "entry_to_last_city", "start_incident_edges", "final_20_tour_edges",
             "last_committed_edge", "final_5_commitments", "final_20_commitments", "longest_edge")
    groups = {"all": rows}
    for family in sorted({row["family"] for row in rows}):
        groups[family] = [row for row in rows if row["family"] == family]
    return {name: dict(
        mean_distinct_tours=float(np.mean([r["distinct_tours"] for r in group])),
        share_of_reference={field: float(np.mean([100 * r[field] / r["reference"] for r in group]))
                            for field in names}) for name, group in groups.items()}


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
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner = ClosingExperiment(args.root, args.output, args.device, smoke=args.smoke)
        try:
            runner.run()
        except (Exception, KeyboardInterrupt) as error:
            status_file = runner.output / "status.json"
            previous = json.loads(status_file.read_text()) if status_file.exists() else {}
            write_json(status_file, dict(stage="paused" if isinstance(error, KeyboardInterrupt) else "failed",
                                         during=previous.get("stage"), error=str(error), time=time.time()))
            raise


if __name__ == "__main__":
    main()
