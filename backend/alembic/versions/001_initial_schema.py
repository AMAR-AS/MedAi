"""initial schema

Revision ID: 001
Revises:
Create Date: 2026-11-15
"""
from alembic import op
import sqlalchemy as sa

revision = "001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "patients",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("mrn", sa.String(), nullable=False),
        sa.Column("full_name", sa.String(), nullable=False),
        sa.Column("age", sa.Integer(), nullable=False),
        sa.Column("gender", sa.String(), nullable=False),
        sa.Column("medical_history", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_patients_mrn", "patients", ["mrn"], unique=True)

    op.create_table(
        "examinations",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("patient_id", sa.String(), sa.ForeignKey("patients.id", ondelete="CASCADE"), nullable=False),
        sa.Column("status", sa.String(), nullable=True),
        sa.Column("modality_types", sa.JSON(), nullable=True),
        sa.Column("clinical_indication", sa.Text(), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_examinations_patient_id", "examinations", ["patient_id"])

    op.create_table(
        "modality_results",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("examination_id", sa.String(), sa.ForeignKey("examinations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("modality", sa.String(), nullable=False),
        sa.Column("findings_json", sa.JSON(), nullable=True),
        sa.Column("metrics_json", sa.JSON(), nullable=True),
        sa.Column("artifact_path", sa.String(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_modality_results_examination_id", "modality_results", ["examination_id"])

    op.create_table(
        "clinical_reports",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("examination_id", sa.String(), sa.ForeignKey("examinations.id", ondelete="CASCADE"), nullable=False, unique=True),
        sa.Column("status", sa.String(), nullable=True),
        sa.Column("indication", sa.Text(), nullable=True),
        sa.Column("findings_text", sa.Text(), nullable=True),
        sa.Column("impression_text", sa.Text(), nullable=True),
        sa.Column("recommendations_text", sa.Text(), nullable=True),
        sa.Column("limitations", sa.Text(), nullable=True),
        sa.Column("qa_validation_json", sa.JSON(), nullable=True),
        sa.Column("doctor_notes", sa.Text(), nullable=True),
        sa.Column("approved_by", sa.String(), nullable=True),
        sa.Column("approved_at", sa.DateTime(), nullable=True),
        sa.Column("version", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )


def downgrade():
    op.drop_table("clinical_reports")
    op.drop_table("modality_results")
    op.drop_table("examinations")
    op.drop_table("patients")
