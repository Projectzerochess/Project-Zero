
"""
Project Zero - Model Manager
Version: 0.5

Manages trained neural network models.

Features:
- Check candidate model status
- Verify evaluation reports before approval
- Verify candidate SHA-256 fingerprints
- Validate neural network architecture
- Require manual approval
- Back up the previous approved model
- Fingerprint and validate backups
- Validate backups before rollback
- Restore the previous model if replacement fails
- Keep approved model manifests synchronized
- Track the currently approved model

Run from the project folder:

    python engine/model_manager.py status
    python engine/model_manager.py list-backups
    python engine/model_manager.py approve --evaluation PATH
    python engine/model_manager.py rollback
"""

import argparse
import hashlib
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

CANDIDATE_MODEL = (
    CANDIDATE_FOLDER / "project_zero_candidate.pt"
)

APPROVED_MODEL = (
    APPROVED_FOLDER / "project_zero_approved.pt"
)

APPROVED_MANIFEST = (
    APPROVED_FOLDER / "approved_model.json"
)


# --------------------------------------------------
# GENERAL HELPERS
# --------------------------------------------------

def timestamp():
    """Return a timestamp suitable for filenames."""

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )


def ensure_folders():
    """Create model folders if they do not exist."""

    CANDIDATE_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    APPROVED_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    BACKUP_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )


def load_json(path):
    """Load a JSON file."""

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    """Save JSON safely using a temporary file."""

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    try:
        with open(
            temporary_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                allow_nan=False
            )

            file.flush()
            import os
            os.fsync(file.fileno())

        temporary_path.replace(path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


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
        return torch.load(
            path,
            map_location="cpu"
        )


def copy_file(source, destination):
    """Copy a file through a temporary destination."""

    temporary_path = destination.with_name(
        destination.name + ".tmp"
    )

    try:
        shutil.copy2(
            source,
            temporary_path
        )

        temporary_path.replace(destination)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


# --------------------------------------------------
# SHA-256 FINGERPRINT
# --------------------------------------------------

def calculate_sha256(path):
    """Calculate the SHA-256 fingerprint of a file."""

    if not path.exists():
        raise RuntimeError(
            f"Cannot calculate fingerprint. File not found: {path}"
        )

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


def verify_sha256(path, expected_hash):
    """Check that a file matches an expected SHA-256 fingerprint."""

    if (
        not isinstance(expected_hash, str)
        or len(expected_hash) != 64
        or any(
            character not in "0123456789abcdefABCDEF"
            for character in expected_hash
        )
    ):
        raise RuntimeError(
            "Expected SHA-256 fingerprint has an invalid format."
        )

    actual_hash = calculate_sha256(path)

    if actual_hash.lower() != expected_hash.lower():
        raise RuntimeError(
            f"SHA-256 fingerprint mismatch: {path.name}"
        )

    return True


# --------------------------------------------------
# MODEL VALIDATION
# --------------------------------------------------

def validate_checkpoint(path):
    """
    Validate a model checkpoint.

    Checks:
    - The checkpoint exists.
    - The checkpoint has a valid dictionary format.
    - A model state dictionary exists.
    - The weights match Project Zero's architecture.
    """

    if not path.exists():
        raise RuntimeError(
            f"Model file not found: {path}"
        )

    checkpoint = load_checkpoint(path)

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            "Checkpoint has an invalid format."
        )

    state_dict = checkpoint.get(
        "model_state_dict"
    )

    if not isinstance(state_dict, dict):
        raise RuntimeError(
            "Checkpoint has no valid model_state_dict."
        )

    # Import the official Project Zero architecture.
    training_folder = PROJECT_ROOT / "training"

    if str(training_folder) not in sys.path:
        sys.path.insert(0, str(training_folder))

    from model import create_model

    model = create_model()

    try:
        model.load_state_dict(
            state_dict,
            strict=True
        )

    except RuntimeError as error:
        raise RuntimeError(
            "Model architecture validation failed: "
            f"{error}"
        ) from error

    return checkpoint


def validate_manifest(path, model_path=None):
    """
    Validate a model manifest.

    If a model path is supplied, verify its fingerprint
    when the manifest contains one.

    Supports older manifests that used
    candidate_model_sha256 for the approved file.
    """

    if not path.exists():
        raise RuntimeError(
            f"Model manifest not found: {path}"
        )

    try:
        manifest = load_json(path)

    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Could not read model manifest: {error}"
        ) from error

    if not isinstance(manifest, dict):
        raise RuntimeError(
            "Model manifest has an invalid format."
        )

    if manifest.get("project") != "Project Zero":
        raise RuntimeError(
            "Model manifest belongs to another project."
        )

    if model_path is not None:

        expected_hash = manifest.get(
            "approved_model_sha256"
        )

        # Compatibility with manifests created by v0.4.
        if expected_hash is None:
            expected_hash = manifest.get(
                "candidate_model_sha256"
            )

        if expected_hash is not None:
            verify_sha256(
                model_path,
                expected_hash
            )

    return manifest


def create_model_manifest(
    checkpoint,
    model_hash,
    approved_at=None,
    extra_information=None
):
    """Create a consistent manifest for an approved model."""

    manifest = {
        "project": "Project Zero",

        "model_version": checkpoint.get(
            "model_version",
            "Unknown"
        ),

        "approved_at": (
            approved_at
            or datetime.now().isoformat()
        ),

        "approved_model": str(
            APPROVED_MODEL.relative_to(PROJECT_ROOT)
        ),

        "approved_model_sha256": model_hash,

        "approved_hash_algorithm": "SHA-256"
    }

    if extra_information:
        manifest.update(extra_information)

    return manifest


# --------------------------------------------------
# MODEL STATUS
# --------------------------------------------------

def get_approved_information():
    """Read information about the approved model."""

    if not APPROVED_MANIFEST.exists():
        return None

    try:
        return validate_manifest(
            APPROVED_MANIFEST,
            APPROVED_MODEL
        )

    except RuntimeError:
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

        try:
            print(
                "Candidate SHA-256:",
                calculate_sha256(CANDIDATE_MODEL)
            )
        except RuntimeError as error:
            print("Candidate fingerprint error:", error)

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
                information.get(
                    "model_version",
                    "Unknown"
                )
            )

            print(
                "Approved at:",
                information.get(
                    "approved_at",
                    "Unknown"
                )
            )

            print(
                "Approved fingerprint:",
                "VERIFIED"
            )

        else:

            print(
                "Approved model manifest: "
                "MISSING, INVALID, OR FINGERPRINT MISMATCH"
            )

    else:

        print("Approved model: NONE")

    print("\n================================\n")


# --------------------------------------------------
# EVALUATION VERIFICATION
# --------------------------------------------------

def verify_evaluation(evaluation_path):
    """
    Verify that an evaluation report is valid.

    Requires:
    - Explicit passing result.
    - Even number of requested games.
    - All games completed.
    - No incomplete games.
    - Valid passing score.
    - Correct candidate model path.
    - Matching SHA-256 candidate fingerprint.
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
        ) from error

    if not isinstance(report, dict):
        raise RuntimeError(
            "Evaluation report has an invalid format."
        )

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
            "The evaluation report has invalid game totals."
        )

    if requested < 2 or requested % 2 != 0:
        raise RuntimeError(
            "The evaluation must contain an even number "
            "of requested games."
        )

    if completed != requested:
        raise RuntimeError(
            f"Only {completed} of {requested} games completed."
        )

    incomplete = report.get("incomplete_games")

    if not isinstance(incomplete, list):
        raise RuntimeError(
            "The incomplete_games field is invalid."
        )

    if incomplete:
        raise RuntimeError(
            f"Incomplete games found: {incomplete}"
        )

    incomplete_count = report.get(
        "incomplete_game_count"
    )

    if (
        not isinstance(incomplete_count, int)
        or isinstance(incomplete_count, bool)
        or incomplete_count != 0
    ):
        raise RuntimeError(
            "The evaluation report indicates incomplete games."
        )

    score = report.get(
        "candidate_score_percentage"
    )

    minimum_score = report.get(
        "minimum_passing_score"
    )

    if (
        not isinstance(score, (int, float))
        or isinstance(score, bool)
        or not math.isfinite(score)
    ):
        raise RuntimeError(
            "Candidate score is invalid."
        )

    if (
        not isinstance(minimum_score, (int, float))
        or isinstance(minimum_score, bool)
        or not math.isfinite(minimum_score)
    ):
        raise RuntimeError(
            "Minimum passing score is invalid."
        )

    if not 0 <= score <= 100:
        raise RuntimeError(
            "Candidate score is outside the 0-100 range."
        )

    if not 0 <= minimum_score <= 100:
        raise RuntimeError(
            "Minimum passing score is outside the 0-100 range."
        )

    if score < minimum_score:
        raise RuntimeError(
            "Candidate score is below the passing threshold."
        )

    recorded_path = report.get("candidate_model")

    if not isinstance(recorded_path, str) or not recorded_path.strip():
        raise RuntimeError(
            "Evaluation report does not identify its candidate model."
        )

    recorded = Path(recorded_path)

    if not recorded.is_absolute():
        recorded = PROJECT_ROOT / recorded

    if recorded.resolve() != CANDIDATE_MODEL.resolve():
        raise RuntimeError(
            "Evaluation report belongs to a different model."
        )

    if report.get("candidate_hash_algorithm") != "SHA-256":
        raise RuntimeError(
            "Evaluation report has no supported hash algorithm."
        )

    recorded_hash = report.get(
        "candidate_model_sha256"
    )

    if (
        not isinstance(recorded_hash, str)
        or len(recorded_hash) != 64
        or any(
            character not in "0123456789abcdefABCDEF"
            for character in recorded_hash
        )
    ):
        raise RuntimeError(
            "Evaluation report has an invalid candidate fingerprint."
        )

    current_hash = calculate_sha256(
        CANDIDATE_MODEL
    )

    if current_hash.lower() != recorded_hash.lower():
        raise RuntimeError(
            "Candidate model has changed since evaluation. "
            "A new evaluation is required."
        )

    return report


# --------------------------------------------------
# MODEL BACKUPS
# --------------------------------------------------

def backup_approved_model():
    """Back up the approved model and a matching manifest."""

    if not APPROVED_MODEL.exists():
        return None

    # Validate the current model before backing it up.
    checkpoint = validate_checkpoint(
        APPROVED_MODEL
    )

    model_hash = calculate_sha256(
        APPROVED_MODEL
    )

    backup_name = (
        f"project_zero_approved_{timestamp()}.pt"
    )

    backup_path = BACKUP_FOLDER / backup_name
    backup_manifest_path = backup_path.with_suffix(".json")

    temporary_backup = backup_path.with_name(
        backup_path.name + ".tmp"
    )

    try:
        shutil.copy2(
            APPROVED_MODEL,
            temporary_backup
        )

        verify_sha256(
            temporary_backup,
            model_hash
        )

        validate_checkpoint(
            temporary_backup
        )

        temporary_backup.replace(
            backup_path
        )

        # Preserve the existing manifest information when valid.
        existing_information = {}

        if APPROVED_MANIFEST.exists():

            try:
                existing_information = validate_manifest(
                    APPROVED_MANIFEST,
                    APPROVED_MODEL
                )

            except RuntimeError:
                existing_information = {}

        backup_manifest = create_model_manifest(
            checkpoint,
            model_hash,
            approved_at=existing_information.get(
                "approved_at"
            ),
            extra_information={
                key: value
                for key, value in existing_information.items()
                if key not in {
                    "project",
                    "model_version",
                    "approved_at",
                    "approved_model",
                    "approved_model_sha256",
                    "approved_hash_algorithm"
                }
            }
        )

        backup_manifest["backup_file"] = backup_name

        save_json(
            backup_manifest_path,
            backup_manifest
        )

    except Exception:
        if backup_path.exists():
            backup_path.unlink()

        if backup_manifest_path.exists():
            backup_manifest_path.unlink()

        raise

    finally:
        if temporary_backup.exists():
            temporary_backup.unlink()

    print(
        f"Previous approved model backed up: {backup_name}"
    )

    return backup_path


def list_backups():
    """Display available model backups."""

    ensure_folders()

    backups = sorted(
        BACKUP_FOLDER.glob(
            "project_zero_approved_*.pt"
        ),
        reverse=True
    )

    print("\n================================")
    print(" PROJECT ZERO - MODEL BACKUPS")
    print("================================\n")

    if not backups:

        print("No model backups found.")

    else:

        for index, backup in enumerate(
            backups,
            start=1
        ):

            print(f"{index}. {backup.name}")

            manifest_path = backup.with_suffix(".json")

            if manifest_path.exists():
                print("   Manifest: FOUND")
            else:
                print("   Manifest: MISSING")

    print("\n================================\n")


def restore_previous_state(backup_path):
    """
    Restore the previous approved model and manifest.

    If there was no previous approved model, remove any
    partially installed replacement files.
    """

    temporary_model = APPROVED_FOLDER / (
        "project_zero_restore.tmp"
    )

    temporary_manifest = APPROVED_FOLDER / (
        "approved_model_restore.json.tmp"
    )

    try:

        if backup_path is None:

            if APPROVED_MODEL.exists():
                APPROVED_MODEL.unlink()

            if APPROVED_MANIFEST.exists():
                APPROVED_MANIFEST.unlink()

            return

        if not backup_path.exists():
            raise RuntimeError(
                "The recovery backup could not be found."
            )

        shutil.copy2(
            backup_path,
            temporary_model
        )

        validate_checkpoint(
            temporary_model
        )

        model_hash = calculate_sha256(
            temporary_model
        )

        backup_manifest = backup_path.with_suffix(".json")

        if backup_manifest.exists():

            information = validate_manifest(
                backup_manifest,
                backup_path
            )

            information["approved_model"] = str(
                APPROVED_MODEL.relative_to(PROJECT_ROOT)
            )

            information["approved_model_sha256"] = model_hash
            information["approved_hash_algorithm"] = "SHA-256"

        else:

            checkpoint = validate_checkpoint(
                temporary_model
            )

            information = create_model_manifest(
                checkpoint,
                model_hash,
                extra_information={
                    "restored_from": backup_path.name
                }
            )

        save_json(
            temporary_manifest,
            information
        )

        temporary_model.replace(
            APPROVED_MODEL
        )

        temporary_manifest.replace(
            APPROVED_MANIFEST
        )

    finally:

        if temporary_model.exists():
            temporary_model.unlink()

        if temporary_manifest.exists():
            temporary_manifest.unlink()


# --------------------------------------------------
# APPROVE CANDIDATE
# --------------------------------------------------

def approve_candidate(evaluation_path):
    """
    Approve a candidate model after evaluation
    and explicit user confirmation.
    """

    ensure_folders()

    print("\n================================")
    print(" PROJECT ZERO - MODEL APPROVAL")
    print("================================\n")

    print("Checking evaluation report...")

    report = verify_evaluation(
        evaluation_path
    )

    print("Evaluation report: VERIFIED")

    print("\nValidating candidate model...")

    candidate_hash = report[
        "candidate_model_sha256"
    ]

    temporary_model = APPROVED_FOLDER / (
        "project_zero_approved.tmp"
    )

    temporary_manifest = APPROVED_FOLDER / (
        "approved_model.json.tmp"
    )

    try:
        # Copy the exact candidate that was evaluated.
        shutil.copy2(
            CANDIDATE_MODEL,
            temporary_model
        )

        verify_sha256(
            temporary_model,
            candidate_hash
        )

        # Use metadata from the exact copied checkpoint.
        checkpoint = validate_checkpoint(
            temporary_model
        )

        print("Candidate checkpoint is valid.")
        print("Candidate fingerprint: VERIFIED")

        score = report["candidate_score_percentage"]

        print("\nEvaluation: PASSED")

        print(
            f"Games completed: {report['games_completed']}"
        )

        print(f"Candidate score: {score}%")

        print(
            "Minimum passing score:",
            f"{report['minimum_passing_score']}%"
        )

        print("\nIMPORTANT:")
        print("You are about to replace the approved model.")
        print("The previous model will be backed up.")
        print()
        print("Only approve this model if you have reviewed")
        print("the evaluation results and want to promote it.")
        print()

        confirmation = input(
            "Type APPROVE to approve this model: "
        ).strip()

        if confirmation != "APPROVE":

            print("\nApproval cancelled.")
            return False

        manifest = create_model_manifest(
            checkpoint,
            candidate_hash,
            extra_information={
                "candidate_model": str(
                    CANDIDATE_MODEL.relative_to(PROJECT_ROOT)
                ),

                "candidate_model_sha256": candidate_hash,

                "candidate_hash_algorithm": "SHA-256",

                "evaluation_report": str(
                    evaluation_path
                ),

                "evaluation_score": score,

                "minimum_passing_score": report[
                    "minimum_passing_score"
                ],

                "games_completed": report[
                    "games_completed"
                ],

                "games_requested": report[
                    "games_requested"
                ]
            }
        )

        save_json(
            temporary_manifest,
            manifest
        )

        previous_backup = None
        replacement_started = False

        try:
            # Back up the previous approved model.
            # If this fails, the approved model is untouched.
            previous_backup = backup_approved_model()

            replacement_started = True

            temporary_model.replace(
                APPROVED_MODEL
            )

            temporary_manifest.replace(
                APPROVED_MANIFEST
            )

            # Verify the installed model and manifest together.
            validate_checkpoint(
                APPROVED_MODEL
            )

            validate_manifest(
                APPROVED_MANIFEST,
                APPROVED_MODEL
            )

        except Exception as error:

            if replacement_started:

                print("\nApproval replacement failed.")
                print("Attempting to restore the previous model...")

                try:
                    restore_previous_state(
                        previous_backup
                    )

                except Exception as restore_error:

                    raise RuntimeError(
                        "Approval failed and automatic restoration "
                        f"also failed: {restore_error}. "
                        "Do not delete the backup files."
                    ) from error

                raise RuntimeError(
                    "Approval failed. The previous model "
                    f"was restored: {error}"
                ) from error

            raise

    finally:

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
            BACKUP_FOLDER.glob(
                "project_zero_approved_*.pt"
            ),
            reverse=True
        )

        if not backups:
            raise RuntimeError(
                "No model backups are available."
            )

        backup_path = backups[0]

    # Prevent selecting a file outside the backup folder.
    if (
        backup_path.resolve().parent
        != BACKUP_FOLDER.resolve()
    ):
        raise RuntimeError(
            "Invalid backup location."
        )

    if not backup_path.exists():
        raise RuntimeError(
            f"Backup not found: {backup_path.name}"
        )

    print("\nValidating selected backup...")

    checkpoint = validate_checkpoint(
        backup_path
    )

    backup_manifest = backup_path.with_suffix(".json")

    if backup_manifest.exists():

        validate_manifest(
            backup_manifest,
            backup_path
        )

    print("Backup model is valid.")

    print("\n================================")
    print(" PROJECT ZERO - MODEL ROLLBACK")
    print("================================\n")

    print(f"Selected backup: {backup_path.name}")
    print("The current approved model will be backed up first.")
    print()

    confirmation = input(
        "Type ROLLBACK to restore this model: "
    ).strip()

    if confirmation != "ROLLBACK":

        print("\nRollback cancelled.")
        return False

    temporary_model = APPROVED_FOLDER / (
        "project_zero_approved.tmp"
    )

    temporary_manifest = APPROVED_FOLDER / (
        "approved_model.json.tmp"
    )

    try:
        shutil.copy2(
            backup_path,
            temporary_model
        )

        model_hash = calculate_sha256(
            temporary_model
        )

        verify_sha256(
            temporary_model,
            model_hash
        )

        if backup_manifest.exists():

            information = validate_manifest(
                backup_manifest,
                backup_path
            )

            information["approved_model"] = str(
                APPROVED_MODEL.relative_to(PROJECT_ROOT)
            )

            information["approved_model_sha256"] = model_hash
            information["approved_hash_algorithm"] = "SHA-256"

        else:

            information = create_model_manifest(
                checkpoint,
                model_hash,
                extra_information={
                    "restored_from": backup_path.name
                }
            )

        save_json(
            temporary_manifest,
            information
        )

        # Validate the prepared restoration files.
        validate_checkpoint(
            temporary_model
        )

        previous_backup = backup_approved_model()
        replacement_started = True

        try:
            temporary_model.replace(
                APPROVED_MODEL
            )

            temporary_manifest.replace(
                APPROVED_MANIFEST
            )

            validate_manifest(
                APPROVED_MANIFEST,
                APPROVED_MODEL
            )

        except Exception as error:

            if replacement_started:

                print("\nRollback failed.")
                print("Attempting to restore the previous model...")

                try:
                    restore_previous_state(
                        previous_backup
                    )

                except Exception as restore_error:

                    raise RuntimeError(
                        "Rollback failed and automatic restoration "
                        f"also failed: {restore_error}. "
                        "Do not delete the backup files."
                    ) from error

                raise RuntimeError(
                    "Rollback failed. The previous model "
                    f"was restored: {error}"
                ) from error

            raise

    finally:

        if temporary_model.exists():
            temporary_model.unlink()

        if temporary_manifest.exists():
            temporary_manifest.unlink()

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

            evaluation_path = Path(
                args.evaluation
            )

            if not evaluation_path.is_absolute():

                evaluation_path = (
                    PROJECT_ROOT / evaluation_path
                )

            approve_candidate(
                evaluation_path
            )

        elif args.command == "rollback":

            rollback_model(
                args.backup
            )

    except Exception as error:

        print(
            f"\nModel Manager Error: {error}"
        )

        sys.exit(1)


if __name__ == "__main__":
    main()
