"""Run a comparison command from the repository root, with no import of optional frameworks here."""
import runpy
import sys

COMMANDS = {
    "a_train": "routes.yolo26.train",
    "a_verify": "routes.yolo26.verify",
    "b_train": "routes.armornet.train",
    "b_wide": "routes.armornet.wide",
    "c_cache": "routes.cascade.cache",
    "c_eval": "routes.cascade.evaluate",
    "c_train": "routes.cascade.train",
    "proposal": "routes.cascade.proposal",
    "tiny": "routes.cascade.tiny",
    "t_eval": "routes.cascade.tiny_eval",
    "context_cls": "routes.cascade.context_cls",
    "marker_train": "routes.cascade.marker_train",
    "spatial_fine": "routes.cascade.spatial_fine",
    "u_train": "routes.cascade.u_train",
    "fit_quality": "routes.cascade.fit_quality",
    "independent": "routes.independent.model",
    "check_d": "routes.independent.check",
    "prepare": "preparation.prepare",
    "wide_cache": "preparation.wide_cache",
    "geometry_audit": "preparation.geometry_audit",
    "native_eval": "evaluation.native_eval",
    "verify_runtime": "evaluation.verify_runtime",
    "team_eval": "evaluation.team_eval",
    "sweep": "evaluation.sweep",
    "paired": "evaluation.paired",
    "diagnostic": "evaluation.diagnostic",
    "scorecard": "evaluation.scorecard",
    "cross": "evaluation.cross",
    "port_test": "evaluation.port_test",
    "timings": "evaluation.timings",
    "board_bench": "deployment.bench",
    "export_lab": "deployment.export",
    "stages": "deployment.stages",
    "convert": "preparation.convert",
    "native": "preparation.native",
    "teacher": "routes.yolo26.teacher",
    "audit": "audit",
    "assets": "deployment.assets",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python -m rebuild_compare COMMAND [OPTIONS]\n")
        for name, mod in sorted(COMMANDS.items()):
            print(f"  {name:20} {mod}")
        print("\nRead rebuild_compare/README.md and docs/reproduce.md before training.")
        return
    name = sys.argv.pop(1)
    if name not in COMMANDS:
        raise SystemExit(f"Unknown command {name!r}. See python -m rebuild_compare --help")
    sys.argv[0] = "python -m rebuild_compare " + name
    if (
        name
        in {
            "a_verify",
            "c_cache",
            "fit_quality",
            "check_d",
            "wide_cache",
            "geometry_audit",
            "paired",
            "diagnostic",
            "scorecard",
            "timings",
        }
        and len(sys.argv) > 1
    ):
        import argparse

        parser = argparse.ArgumentParser(
            prog=sys.argv[0],
            description="No additional options. Paths are configured via RM_* environment variables. See rebuild_compare/docs/reproduce.md.",
        )
        parser.parse_args()
    if name not in {"audit", "assets", "board_bench", "stages", "convert", "native"}:
        from rebuild_compare.paths import prepare_work

        prepare_work()
    runpy.run_module("rebuild_compare." + COMMANDS[name], run_name="__main__")


if __name__ == "__main__":
    main()
