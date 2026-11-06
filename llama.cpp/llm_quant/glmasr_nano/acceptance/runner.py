"""Plan acceptance without loading engines; execute only an exactly confirmed candidate."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from .contracts import (ContractError, STAGES, checked_file, identity, native_permit, read,
                        require, sha, validate_authorization, validate_bundle, write)
from .host_environment import validate_host_environment


def container_prefix(bundle, output_root, group):
    root = Path(bundle["repository_root"])
    model = Path(bundle["hf_binding"]["model_root"])
    container_name = "glmasr-acceptance-" + output_root.name + "-" + group
    command = ["docker", "run", "--rm", "--name", container_name, "--network", "none", "--gpus", "device=0", "--read-only",
        "--tmpfs", "/tmp:rw,size=4g", "--shm-size", "2g", "--user", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{root}:{root}:ro", "-v", f"{root}:/workspace:ro", "-v", f"{model}:{model}:ro",
        "-v", f"{output_root}:{output_root}:rw", "-w", str(root),
        "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1",
        "-e", "OMP_NUM_THREADS=4", "-e", "NVIDIA_TF32_OVERRIDE=0", "-e", "CUBLAS_WORKSPACE_CONFIG=:4096:8",
        "-e", "LLAMA_REEX_SAGE_A8W8=0", "-e", "LLAMA_REEX_SAGE_VISION=0", "-e", "LLAMA_REEX_A16W4G64=0",
        "-e", f"PYTHONPATH={root / 'llama.cpp'}"]
    if group != "hf":
        binary = next(a for a in bundle["native_bindings"][group]["artifacts"] if a["role"] == "binary")
        command += ["-e", "LD_LIBRARY_PATH=" + str(Path(binary["path"]).parent)]
    return command + [bundle["runtime_image"]]


def build_plan(bundle_path, bundle, decisions_path=None, confirmation_path=None, confirmation_sha=None, output_root=None):
    output_root = Path(output_root or bundle["planned_output_root"]).resolve()
    require(output_root == Path(bundle["planned_output_root"]).resolve(), "execution output differs from the frozen run plan")
    host_interpreter = validate_host_environment(bundle)
    common = ["--bundle", str(Path(bundle_path).resolve()), "--decisions", str(Path(decisions_path).resolve()) if decisions_path else "<confirmed-decisions.json>",
        "--confirmation", str(Path(confirmation_path).resolve()) if confirmation_path else "<real-user-confirmation.json>",
        "--confirmation-sha", confirmation_sha or "<explicit-confirmation-file-sha256>"]
    commands = []
    for group in STAGES:
        command = container_prefix(bundle, output_root, group)
        destination = output_root / group
        if group == "hf":
            command += ["python3", "-m", "llm_quant.glmasr_nano.acceptance.hf", *common, "--output", str(destination)]
        else:
            binding = bundle["native_bindings"][group]
            config = binding["effective_config"]
            binary = next(a["path"] for a in binding["artifacts"] if a["role"] == "binary")
            command += [binary, binding["models"]["text"]["path"], binding["models"]["audio"]["path"],
                binding["selection"]["path"], str(destination), config["backend"],
                "--acceptance-permit", str(output_root / (group + "-permit.json")),
                "--group", group, "--input-mode", config["input_mode"], "--kv-type", config["kv_type"],
                "--n-ctx", str(config["context"]), "--max-new-tokens", str(config["max_new_tokens"]),
                "--n-batch", str(config["n_batch"]), "--n-ubatch", str(config["n_ubatch"]),
                "--threads", str(config["threads"])]
        if "resource_observer" in bundle:
            command = [host_interpreter, bundle["resource_observer"]["path"], "--container",
                "glmasr-acceptance-" + output_root.name + "-" + group,
                "--output", str(output_root / (group + "-resources.json")), "--", *command]
        commands.append({"stage": group, "argv": command, "samples_expected": bundle["sample_count"], "output": str(destination)})
    root = Path(bundle["repository_root"])
    commands.append({"stage": "score-and-critical-contract", "argv": ["env", "PYTHONDONTWRITEBYTECODE=1",
        f"PYTHONPATH={root / 'llama.cpp'}:{root / 'runs/glm-asr-nano-m0-public-20261102/deps'}",
        host_interpreter, "-m", "llm_quant.glmasr_nano.acceptance.score",
        *common, "--producers-root", str(output_root), "--output", str(output_root / "scored")], "samples_expected_per_group": bundle["sample_count"]})
    return {"schema": "glmasr-acceptance-no-load-plan-v1", "bundle": identity(bundle_path),
        "sample_count_per_group": bundle["sample_count"], "groups": STAGES, "output_root": str(output_root),
        "commands": commands, "test_fixture": bundle["test_fixture"], "executed": False,
        "dry_run_operations": ["read JSON metadata", "check file sizes and SHA256", "write plan and missing conditions"],
        "inference_driver_calls": 0, "model_loads": 0, "contexts_created": 0, "gpu_jobs_submitted": 0,
        "verified_host_interpreter": host_interpreter,
        "hf_independent_file_parity": "UNVERIFIED", "formal_quality_accepted": False}


def missing_decisions():
    return ["choose four group/language quality budgets and coverage gate",
        "confirm exact reference policy and all reference annotations",
        "record four real name fact decisions and risk dispositions",
        "resolve current candidate versus strict-name and dev-budget conflicts",
        "complete independent review of this exact source/build/bundle",
        "supply a real confirmation naming exact bundle and chosen decision-payload SHA",
        "authorize the exact hf/structure/product holdout run separately from budget approval"]


def execute_plan(plan, authorized, bundle_path, decisions_path, confirmation_path, progress=None):
    require(authorized["bundle"]["test_fixture"] is False, "synthetic authorization cannot execute inference")
    validate_host_environment(authorized["bundle"])
    output_root = Path(plan["output_root"])
    require(not output_root.exists(), "formal output directory must be new")
    output_root.mkdir(parents=True)
    if progress is not None:
        progress["created_output"] = True
    for group in ["structure", "product"]:
        write(output_root / (group + "-permit.json"), native_permit(authorized, group, bundle_path, decisions_path, confirmation_path))
    executed = []
    for stage in plan["commands"]:
        validate_authorization(bundle_path, decisions_path, confirmation_path, authorized["confirmation_sha256"])
        validate_host_environment(authorized["bundle"])
        log = output_root / (stage["stage"] + ".log")
        with log.open("xb") as stream:
            result = subprocess.run(stage["argv"], cwd=authorized["bundle"]["repository_root"],
                                    stdout=stream, stderr=subprocess.STDOUT, check=False)
        executed.append({"stage": stage["stage"], "argv": stage["argv"], "exit_code": result.returncode,
                         "log": identity(log)})
        write(output_root / "execution-so-far-{:02d}.json".format(len(executed)), executed)
        if result.returncode:
            write(output_root / "execution-failed.json", {"status": "failed", "commands": executed,
                "accuracy_computed_on_partial_subset": False, "formal_quality_accepted": False})
            return 2
    validate_authorization(bundle_path, decisions_path, confirmation_path, authorized["confirmation_sha256"])
    write(output_root / "execution.json", {"commands": executed, "bundle": identity(bundle_path),
        "decision_record": identity(decisions_path), "confirmation": identity(confirmation_path),
        "status": "executed_pending_independent_result_review", "formal_quality_accepted": False})
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--confirmation-sha")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        bundle = validate_bundle(args.bundle)
        plan = build_plan(args.bundle, bundle, args.decisions, args.confirmation, args.confirmation_sha, args.output_root)
        if args.dry_run:
            try:
                validate_authorization(args.bundle, args.decisions, args.confirmation, args.confirmation_sha,
                                       synthetic=bundle["test_fixture"])
                readiness, reason = True, None
            except (ContractError, KeyError, TypeError, OSError) as error:
                readiness, reason = False, str(error)
            plan.update({"status": "proposal_plan_only_no_inference", "authorization_contract_complete": readiness,
                "real_execution_authorized": readiness and not bundle["test_fixture"],
                "unmet_conditions": [] if readiness else missing_decisions(), "rejection_reason": reason})
            write(args.report, plan)
            return 0
        authorized = validate_authorization(args.bundle, args.decisions, args.confirmation, args.confirmation_sha)
        plan.update({"status": "authorized_exact_execution_requested", "real_execution_authorized": True})
        write(args.report, plan)
    except (ContractError, KeyError, TypeError, OSError, ValueError) as error:
        write(args.report, {"status": "rejected_before_inference", "reason": str(error),
            "inference_driver_calls": 0, "model_loads": 0, "gpu_jobs_submitted": 0,
            "formal_quality_accepted": False})
        return 2
    progress = {"created_output": False}
    try:
        return execute_plan(plan, authorized, args.bundle, args.decisions, args.confirmation, progress)
    except (ContractError, KeyError, TypeError, OSError, ValueError) as error:
        output_root = Path(plan["output_root"])
        if progress["created_output"]:
            write(output_root / "runner-exception.json", {"status": "execution_error", "reason": str(error),
                "executed_logs": [str(p) for p in sorted(output_root.glob("*.log"))],
                "formal_quality_accepted": False, "partial_subset_scored": False})
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
