
"""
Project Zero - Model Manager
Version: 0.2

Manages trained neural network models.

Features:
- Check candidate model status
- Verify evaluation reports before approval
- Require manual approval
- Back up the previous approved model
- Roll back to an earlier approved model
- Track the currently approved model
- Validate evaluation scores and incomplete games

Run from the project folder:

    python engine/model_manager.py status
    python engine/model_manager.py list-backups
    python engine/model_manager.py approve --evaluation PATH
    python engine/model_manager.py rollback
"""

import argparse
import json
import math
import shutil
import sys

from datetime import datetime
from pathlib import Path

import torch


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CANDIDATE_FOLDER = PROJECT_ROOT / "models" / "candidate"
APPROVED_FOLDER = PROJECT_ROOT / "models" / "approved"
BACKUP_FOLDER = PROJECT_ROOT / "models" / "backups"
ANALYSIS_FOLDER = PROJECT_ROOT / "training" / "analysis"

CANDIDATE_MODEL = CANDIDATE_FOLDER / "project_zero_candidate.pt"
APPROVED_MODEL = APPROVED_FOLDER / "project_zero_approved.pt"
APPROVED_MANIFEST = APPROVED_FOLDER / "approved_model.json"


# --------------------------------------------------
# GENERAL HELPERS
# --------------------------------------------------

def timestamp():
    """Return a timestamp suitable for filenames."""
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def ensure_folders():
    """Create model folders if they do not exist."""
    CANDIDATE_FOLDER.mkdir(parents=True, exist_ok=True)
    APPROVED_FOLDER.mkdir(parents=True, exist_ok=True)
    BACKUP_FOLDER.mkdir(parents=True, exist_ok=True)


def load_json(path):
    """Load a JSON file."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    """Save JSON safely using a temporary file."""
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    temporary_path.replace(path)


def load_checkpoint(path):
    """Load a model checkpoint safely where supported."""
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )
    except TypeError:
        # Compatibility with older PyTorch versions.
        return torch.load(path, map_location="cpu")


# --------------------------------------------------
# MODEL STATUS
# --------------------------------------------------

def get_approved_information():
    """Read information about the approved model."""
    if not APPROVED_MANIFEST.exists():
        return None

    try:
        return load_json(APPROVED_MANIFEST)
    except (OSError, json.JSONDecodeError):
        return None


def show_status():
    """Display the current model status."""
    ensure_folders()

    print("\n================================")
    print(" PROJECT ZERO - MODEL STATUS")
    print("================================\n")

    if CANDIDATE_MODEL.exists():
        print("Candidate model: FOUND")
        print(f"Location: {CANDIDATE_MODEL}")
    else:
        print("Candidate model: NOT FOUND")

    print()

    if APPROVED_MODEL.exists():
        print("Approved model: FOUND")
        print(f"Location: {APPROVED_MODEL}")

        information = get_approved_information()

        if information:
            print(
                "Model version:",
                information.get("model_version", "Unknown")
            )
            print(
                "Approved at:",
                information.get("approved_at", "Unknown")
            )
        else:
            print("Approved model manifest: MISSING OR INVALID")
    else:
        print("Approved model: NONE")

    print("\n================================\n")


# --------------------------------------------------
# EVALUATION VERIFICATION
# --------------------------------------------------

def verify_evaluation(evaluation_path):
    """
    Check that an evaluation report exists and passed.

    The evaluation must:
    - Explicitly report a passing result.
    - Have completed all requested games.
    - Have no incomplete games.
    - Have a valid score meeting the minimum passing score.
    - Refer to the current candidate model.
    """

    if not evaluation_path.exists():
        raise RuntimeError(
            f"Evaluation report not found: {evaluation_path}"
        )

    try:
        report = load_json(evaluation_path)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Could not read evaluation report: {error}"
        )

    if not isinstance(report, dict):
        raise RuntimeError(
            "Evaluation report has an invalid format."
        )

    # Require an explicit passing result.
    if report.get("evaluation_passed") is not True:
        raise RuntimeError(
            "The evaluation report does not confirm a passing result."
        )

    requested = report.get("games_requested")
    completed = report.get("games_completed")

    if (
        not isinstance(requested, int)
        or isinstance(requested, bool)
        or not isinstance(completed, int)
        or isinstance(completed, bool)
    ):
        raise RuntimeError(
            "The evaluation report is missing valid game totals."
        )

    if requested < 2 or requested % 2 != 0:
        raise RuntimeError(
            "The evaluation report does not contain a valid "
            "even number of requested games."
        )

    if completed != requested:
        raise RuntimeError(
            f"Only {completed} of {requested} requested games completed."
        )

    # Version 0.3 stores incomplete game numbers as a list.
    incomplete = report.get("incomplete_games")

    if not isinstance(incomplete, list):
        raise RuntimeError(
            "The evaluation report has an invalid incomplete_games list."
        )

    if incomplete:
        raise RuntimeError(
            f"The evaluation report contains incomplete games: {incomplete}"
        )

    if report.get("incomplete_game_count") != 0:
        raise RuntimeError(
            "The evaluation report indicates incomplete games."
        )

    # Check that the candidate actually achieved its passing score.
    score = report.get("candidate_score_percentage")
    minimum_score = report.get("minimum_passing_score")

    if (
        not isinstance(score, (int, float))
        or isinstance(score, bool)
        or not math.isfinite(score)
    ):
        raise RuntimeError(
            "The evaluation report has an invalid candidate score."
        )

    if (
        not isinstance(minimum_score, (int, float))
        or isinstance(minimum_score, bool)
        or not math.isfinite(minimum_score)
    ):
        raise RuntimeError(
            "The evaluation report has an invalid minimum passing score."
        )

    if not 0 <= score <= 100 or not 0 <= minimum_score <= 100:
        raise RuntimeError(
            "The evaluation score is outside the valid 0-100 range."
        )

    if score < minimum_score:
        raise RuntimeError(
            "The candidate score is below the minimum passing score."
        )

    # Check the candidate path recorded in the report.
    recorded_path = report.get("candidate_model")

    if not recorded_path:
        raise RuntimeError(
            "The evaluation report does not identify its candidate model."
        )

    recorded = Path(recorded_path)

    if not recorded.is_absolute():
        recorded = PROJECT_ROOT / recorded

    if recorded.resolve() != CANDIDATE_MODEL.resolve():
        raise RuntimeError(
            "This evaluation report belongs to a different model."
        )

    return report


# --------------------------------------------------
# MODEL BACKUPS
# --------------------------------------------------

def backup_approved_model():
    """Back up the current approved model before replacing it."""
    if not APPROVED_MODEL.exists():
        return None

    backup_name = (
        f"project_zero_approved_{timestamp()}.pt"
    )

    backup_path = BACKUP_FOLDER / backup_name

    shutil.copy2(APPROVED_MODEL, backup_path)

    print(f"Previous approved model backed up: {backup_name}")

    if APPROVED_MANIFEST.exists():
        manifest_backup = backup_path.with_suffix(".json")
        shutil.copy2(APPROVED_MANIFEST, manifest_backup)

    return backup_path


def list_backups():
    """Display available model backups."""
    ensure_folders()

    backups = sorted(
        BACKUP_FOLDER.glob("project_zero_approved_*.pt"),
        reverse=True
    )

    print("\n================================")
    print(" PROJECT ZERO - MODEL BACKUPS")
    print("================================\n")

    if not backups:
        print("No model backups found.")
    else:
        for index, backup in enumerate(backups, start=1):
            print(f"{index}. {backup.name}")

    print("\n================================\n")


# --------------------------------------------------
# APPROVE CANDIDATE
# --------------------------------------------------

def approve_candidate(evaluation_path):
    """
    Approve a candidate model after successful evaluation
    and explicit user confirmation.
    """
    ensure_folders()

    print("\n================================")
    print(" PROJECT ZERO - MODEL APPROVAL")
    print("================================\n")

    if not CANDIDATE_MODEL.exists():
        raise RuntimeError("No candidate model was found.")

    print("Checking candidate checkpoint...")

    checkpoint = load_checkpoint(CANDIDATE_MODEL)

    if not isinstance(checkpoint, dict):
        raise RuntimeError("Invalid candidate checkpoint.")

    if "model_state_dict" not in checkpoint:
        raise RuntimeError(
            "Candidate checkpoint has no model_state_dict."
        )

    print("Candidate checkpoint is valid.")

    print("\nChecking evaluation report...")

    report = verify_evaluation(evaluation_path)

    score = report["candidate_score_percentage"]

    print("Evaluation: PASSED")
    print(f"Games completed: {report['games_completed']}")
    print(f"Candidate score: {score}%")
    print(
        "Minimum passing score:",
        f"{report['minimum_passing_score']}%"
    )

    print("\nIMPORTANT:")
    print("You are about to replace the approved model.")
    print("The previous approved model will be backed up.")
    print()
    print("Only approve this model if you have reviewed")
    print("the evaluation results and want to promote it.")
    print()

    confirmation = input(
        'Type APPROVE to approve this model: '
    ).strip()

    if confirmation != "APPROVE":
        print("\nApproval cancelled.")
        return False

    # Prepare the new manifest before replacing the model.
    manifest = {
        "project": "Project Zero",
        "model_version": checkpoint.get(
            "model_version", "Unknown"
        ),
        "approved_at": datetime.now().isoformat(),
        "candidate_model": str(
            CANDIDATE_MODEL.relative_to(PROJECT_ROOT)
        ),
        "approved_model": str(
            APPROVED_MODEL.relative_to(PROJECT_ROOT)
        ),
        "evaluation_report": str(evaluation_path),
        "evaluation_score": score,
        "minimum_passing_score": report["minimum_passing_score"],
        "games_completed": report["games_completed"],
        "games_requested": report["games_requested"]
    }

    temporary_model = APPROVED_FOLDER / (
        "project_zero_approved.tmp"
    )

    temporary_manifest = APPROVED_FOLDER / (
        "approved_model.json.tmp"
    )

    try:
        # Prepare both replacement files first.
        shutil.copy2(CANDIDATE_MODEL, temporary_model)

        with open(
            temporary_manifest,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(manifest, file, indent=4)

        # Back up the existing approved model.
        backup_approved_model()

        # Replace the approved model and its manifest.
        temporary_model.replace(APPROVED_MODEL)
        temporary_manifest.replace(APPROVED_MANIFEST)

    finally:
        # Clean up temporary files if anything went wrong.
        if temporary_model.exists():
            temporary_model.unlink()

        if temporary_manifest.exists():
            temporary_manifest.unlink()

    print("\n================================")
    print(" MODEL APPROVED SUCCESSFULLY")
    print("================================")
    print("\nProject Zero now has a new approved model.\n")

    return True


# --------------------------------------------------
# ROLLBACK
# --------------------------------------------------

def rollback_model(backup_name=None):
    """Restore an earlier approved model backup."""
    ensure_folders()

    if backup_name:
        backup_path = BACKUP_FOLDER / backup_name
    else:
        backups = sorted(
            BACKUP_FOLDER.glob("project_zero_approved_*.pt"),
            reverse=True
        )

        if not backups:
            raise RuntimeError("No model backups are available.")

        backup_path = backups[0]

    # Prevent selecting a file outside the backup folder.
    if backup_path.parent.resolve() != BACKUP_FOLDER.resolve():
        raise RuntimeError("Invalid backup location.")

    if not backup_path.exists():
        raise RuntimeError(
            f"Backup not found: {backup_path.name}"
        )

    checkpoint = load_checkpoint(backup_path)

    if not isinstance(checkpoint, dict):
        raise RuntimeError("Backup checkpoint is invalid.")

    if "model_state_dict" not in checkpoint:
        raise RuntimeError("Backup has no model_state_dict.")

    print("\n================================")
    print(" PROJECT ZERO - MODEL ROLLBACK")
    print("================================\n")

    print(f"Selected backup: {backup_path.name}")
    print("The current approved model will be backed up first.")
    print()

    confirmation = input(
        'Type ROLLBACK to restore this model: '
    ).strip()

    if confirmation != "ROLLBACK":
        print("\nRollback cancelled.")
        return False

    backup_approved_model()

    temporary_model = APPROVED_FOLDER / (
        "project_zero_approved.tmp"
    )

    shutil.copy2(backup_path, temporary_model)
    temporary_model.replace(APPROVED_MODEL)

    # Restore the matching manifest when available.
    backup_manifest = backup_path.with_suffix(".json")

    if backup_manifest.exists():
        shutil.copy2(backup_manifest, APPROVED_MANIFEST)
    else:
        save_json(
            APPROVED_MANIFEST,
            {
                "project": "Project Zero",
                "model_version": checkpoint.get(
                    "model_version", "Unknown"
                ),
                "approved_at": datetime.now().isoformat(),
                "restored_from": backup_path.name
            }
        )

    print("\n================================")
    print(" MODEL ROLLED BACK SUCCESSFULLY")
    print("================================\n")

    return True


# --------------------------------------------------
# COMMAND LINE
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Project Zero Model Manager"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    subparsers.add_parser(
        "status",
        help="Show candidate and approved model status"
    )

    subparsers.add_parser(
        "list-backups",
        help="List available model backups"
    )

    approve_parser = subparsers.add_parser(
        "approve",
        help="Approve a successfully evaluated candidate"
    )

    approve_parser.add_argument(
        "--evaluation",
        required=True,
        help="Path to the evaluation JSON report"
    )

    rollback_parser = subparsers.add_parser(
        "rollback",
        help="Restore an earlier approved model"
    )

    rollback_parser.add_argument(
        "--backup",
        help="Specific backup filename to restore"
    )

    args = parser.parse_args()

    try:
        if args.command == "status":
            show_status()

        elif args.command == "list-backups":
            list_backups()

        elif args.command == "approve":
            evaluation_path = Path(args.evaluation)

            if not evaluation_path.is_absolute():
                evaluation_path = PROJECT_ROOT / evaluation_path

            approve_candidate(evaluation_path)

        elif args.command == "rollback":
            rollback_model(args.backup)

    except Exception as error:
        print(f"\nModel Manager Error: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
