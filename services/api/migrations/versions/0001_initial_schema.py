# initial schema (revision 0001, base revision)
from alembic import op
import sqlalchemy as sa


revision = '0001'
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table('models',
    sa.Column('id', sa.String(length=40), nullable=False),
    sa.Column('task', sa.String(length=40), nullable=False),
    sa.Column('license', sa.String(length=200), nullable=False),
    sa.Column('revision', sa.String(length=80), nullable=True),
    sa.Column('available', sa.Boolean(), nullable=False),
    sa.Column('blockedReasons', sa.JSON(), nullable=False),
    sa.Column('checkedAt', sa.DateTime(timezone=True), nullable=False),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_table('users',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('email', sa.String(length=320), nullable=False),
    sa.Column('passwordHash', sa.String(length=200), nullable=False),
    sa.Column('displayName', sa.String(length=200), nullable=True),
    sa.Column('trainingConsent', sa.Boolean(), nullable=False),
    sa.Column('createdAt', sa.DateTime(timezone=True), nullable=False),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('users', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_users_email'), ['email'], unique=True)

    op.create_table('auth_sessions',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('userId', sa.String(length=32), nullable=False),
    sa.Column('refreshTokenHash', sa.String(length=128), nullable=False),
    sa.Column('userAgent', sa.String(length=400), nullable=True),
    sa.Column('createdAt', sa.DateTime(timezone=True), nullable=False),
    sa.Column('expiresAt', sa.DateTime(timezone=True), nullable=False),
    sa.Column('revoked', sa.Boolean(), nullable=False),
    sa.ForeignKeyConstraint(['userId'], ['users.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('refreshTokenHash')
    )
    with op.batch_alter_table('auth_sessions', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_auth_sessions_userId'), ['userId'], unique=False)

    op.create_table('experiments',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('ownerId', sa.String(length=32), nullable=False),
    sa.Column('name', sa.String(length=200), nullable=False),
    sa.Column('config', sa.JSON(), nullable=False),
    sa.Column('status', sa.String(length=20), nullable=False),
    sa.Column('results', sa.JSON(), nullable=True),
    sa.Column('createdAt', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['ownerId'], ['users.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('experiments', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_experiments_ownerId'), ['ownerId'], unique=False)

    op.create_table('projects',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('ownerId', sa.String(length=32), nullable=False),
    sa.Column('name', sa.String(length=200), nullable=False),
    sa.Column('description', sa.Text(), nullable=True),
    sa.Column('subjectType', sa.String(length=40), nullable=False),
    sa.Column('createdAt', sa.DateTime(timezone=True), nullable=False),
    sa.Column('updatedAt', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['ownerId'], ['users.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('projects', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_projects_ownerId'), ['ownerId'], unique=False)

    op.create_table('capture_sessions',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('projectId', sa.String(length=32), nullable=False),
    sa.Column('kind', sa.String(length=20), nullable=False),
    sa.Column('device', sa.JSON(), nullable=True),
    sa.Column('notes', sa.Text(), nullable=True),
    sa.Column('createdAt', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['projectId'], ['projects.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('capture_sessions', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_capture_sessions_projectId'), ['projectId'], unique=False)

    op.create_table('reconstruction_jobs',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('projectId', sa.String(length=32), nullable=False),
    sa.Column('ownerId', sa.String(length=32), nullable=False),
    sa.Column('mode', sa.String(length=30), nullable=False),
    sa.Column('profile', sa.String(length=30), nullable=False),
    sa.Column('objective', sa.String(length=30), nullable=False),
    sa.Column('config', sa.JSON(), nullable=False),
    sa.Column('inputObservationIds', sa.JSON(), nullable=False),
    sa.Column('status', sa.String(length=20), nullable=False),
    sa.Column('currentStage', sa.String(length=60), nullable=True),
    sa.Column('progress', sa.Float(), nullable=True),
    sa.Column('attempt', sa.Integer(), nullable=False),
    sa.Column('cancelRequested', sa.Boolean(), nullable=False),
    sa.Column('error', sa.Text(), nullable=True),
    sa.Column('actionableError', sa.Text(), nullable=True),
    sa.Column('workerId', sa.String(length=100), nullable=True),
    sa.Column('heartbeatAt', sa.DateTime(timezone=True), nullable=True),
    sa.Column('idempotencyKey', sa.String(length=100), nullable=True),
    sa.Column('parentVersionId', sa.String(length=32), nullable=True),
    sa.Column('summary', sa.JSON(), nullable=True),
    sa.Column('createdAt', sa.DateTime(timezone=True), nullable=False),
    sa.Column('startedAt', sa.DateTime(timezone=True), nullable=True),
    sa.Column('finishedAt', sa.DateTime(timezone=True), nullable=True),
    sa.ForeignKeyConstraint(['ownerId'], ['users.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['projectId'], ['projects.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('ownerId', 'idempotencyKey', name='uq_job_idempotency')
    )
    with op.batch_alter_table('reconstruction_jobs', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_reconstruction_jobs_ownerId'), ['ownerId'], unique=False)
        batch_op.create_index(batch_op.f('ix_reconstruction_jobs_projectId'), ['projectId'], unique=False)
        batch_op.create_index(batch_op.f('ix_reconstruction_jobs_status'), ['status'], unique=False)

    op.create_table('artifacts',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('jobId', sa.String(length=32), nullable=False),
    sa.Column('kind', sa.String(length=40), nullable=False),
    sa.Column('stage', sa.String(length=60), nullable=False),
    sa.Column('relativePath', sa.String(length=500), nullable=False),
    sa.Column('storageKey', sa.String(length=500), nullable=False),
    sa.Column('sizeBytes', sa.BigInteger(), nullable=False),
    sa.Column('meta', sa.JSON(), nullable=False),
    sa.Column('createdAt', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['jobId'], ['reconstruction_jobs.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('artifacts', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_artifacts_jobId'), ['jobId'], unique=False)

    op.create_table('exports',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('jobId', sa.String(length=32), nullable=False),
    sa.Column('format', sa.String(length=20), nullable=False),
    sa.Column('options', sa.JSON(), nullable=False),
    sa.Column('artifactId', sa.String(length=32), nullable=True),
    sa.Column('status', sa.String(length=20), nullable=False),
    sa.Column('report', sa.JSON(), nullable=True),
    sa.Column('createdAt', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['jobId'], ['reconstruction_jobs.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('exports', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_exports_jobId'), ['jobId'], unique=False)

    op.create_table('job_events',
    sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
    sa.Column('jobId', sa.String(length=32), nullable=False),
    sa.Column('type', sa.String(length=20), nullable=False),
    sa.Column('payload', sa.JSON(), nullable=False),
    sa.Column('createdAt', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['jobId'], ['reconstruction_jobs.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('job_events', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_job_events_jobId'), ['jobId'], unique=False)

    op.create_table('job_stages',
    sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
    sa.Column('jobId', sa.String(length=32), nullable=False),
    sa.Column('name', sa.String(length=60), nullable=False),
    sa.Column('status', sa.String(length=20), nullable=False),
    sa.Column('progress', sa.Float(), nullable=True),
    sa.Column('message', sa.Text(), nullable=True),
    sa.Column('runtimeSeconds', sa.Float(), nullable=True),
    sa.Column('peakRssBytes', sa.BigInteger(), nullable=True),
    sa.Column('updatedAt', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['jobId'], ['reconstruction_jobs.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('jobId', 'name', name='uq_stage')
    )
    with op.batch_alter_table('job_stages', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_job_stages_jobId'), ['jobId'], unique=False)

    op.create_table('metrics',
    sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
    sa.Column('jobId', sa.String(length=32), nullable=False),
    sa.Column('name', sa.String(length=100), nullable=False),
    sa.Column('value', sa.Float(), nullable=True),
    sa.Column('unit', sa.String(length=30), nullable=True),
    sa.Column('isProxy', sa.Boolean(), nullable=False),
    sa.Column('details', sa.JSON(), nullable=True),
    sa.ForeignKeyConstraint(['jobId'], ['reconstruction_jobs.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('metrics', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_metrics_jobId'), ['jobId'], unique=False)

    op.create_table('observations',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('captureSessionId', sa.String(length=32), nullable=False),
    sa.Column('kind', sa.String(length=20), nullable=False),
    sa.Column('filename', sa.String(length=300), nullable=False),
    sa.Column('storageKey', sa.String(length=500), nullable=False),
    sa.Column('contentType', sa.String(length=100), nullable=False),
    sa.Column('sizeBytes', sa.BigInteger(), nullable=False),
    sa.Column('sha256', sa.String(length=64), nullable=False),
    sa.Column('width', sa.Integer(), nullable=True),
    sa.Column('height', sa.Integer(), nullable=True),
    sa.Column('durationMs', sa.Float(), nullable=True),
    sa.Column('capturedAt', sa.DateTime(timezone=True), nullable=True),
    sa.Column('sensorMetadata', sa.JSON(), nullable=True),
    sa.Column('createdAt', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['captureSessionId'], ['capture_sessions.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('observations', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_observations_captureSessionId'), ['captureSessionId'], unique=False)

    op.create_table('project_versions',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('projectId', sa.String(length=32), nullable=False),
    sa.Column('number', sa.Integer(), nullable=False),
    sa.Column('jobId', sa.String(length=32), nullable=False),
    sa.Column('parentId', sa.String(length=32), nullable=True),
    sa.Column('observationCount', sa.Integer(), nullable=False),
    sa.Column('note', sa.Text(), nullable=True),
    sa.Column('createdAt', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['jobId'], ['reconstruction_jobs.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['projectId'], ['projects.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('projectId', 'number', name='uq_version_number')
    )
    with op.batch_alter_table('project_versions', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_project_versions_projectId'), ['projectId'], unique=False)

    op.create_table('uploads',
    sa.Column('id', sa.String(length=32), nullable=False),
    sa.Column('ownerId', sa.String(length=32), nullable=False),
    sa.Column('captureSessionId', sa.String(length=32), nullable=False),
    sa.Column('filename', sa.String(length=300), nullable=False),
    sa.Column('contentType', sa.String(length=100), nullable=False),
    sa.Column('totalBytes', sa.BigInteger(), nullable=False),
    sa.Column('chunkBytes', sa.Integer(), nullable=False),
    sa.Column('receivedParts', sa.JSON(), nullable=False),
    sa.Column('backendState', sa.JSON(), nullable=False),
    sa.Column('status', sa.String(length=20), nullable=False),
    sa.Column('sensorMetadata', sa.JSON(), nullable=True),
    sa.Column('createdAt', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['captureSessionId'], ['capture_sessions.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['ownerId'], ['users.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('uploads', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_uploads_ownerId'), ['ownerId'], unique=False)



def downgrade() -> None:
    with op.batch_alter_table('uploads', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_uploads_ownerId'))

    op.drop_table('uploads')
    with op.batch_alter_table('project_versions', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_project_versions_projectId'))

    op.drop_table('project_versions')
    with op.batch_alter_table('observations', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_observations_captureSessionId'))

    op.drop_table('observations')
    with op.batch_alter_table('metrics', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_metrics_jobId'))

    op.drop_table('metrics')
    with op.batch_alter_table('job_stages', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_job_stages_jobId'))

    op.drop_table('job_stages')
    with op.batch_alter_table('job_events', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_job_events_jobId'))

    op.drop_table('job_events')
    with op.batch_alter_table('exports', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_exports_jobId'))

    op.drop_table('exports')
    with op.batch_alter_table('artifacts', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_artifacts_jobId'))

    op.drop_table('artifacts')
    with op.batch_alter_table('reconstruction_jobs', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_reconstruction_jobs_status'))
        batch_op.drop_index(batch_op.f('ix_reconstruction_jobs_projectId'))
        batch_op.drop_index(batch_op.f('ix_reconstruction_jobs_ownerId'))

    op.drop_table('reconstruction_jobs')
    with op.batch_alter_table('capture_sessions', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_capture_sessions_projectId'))

    op.drop_table('capture_sessions')
    with op.batch_alter_table('projects', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_projects_ownerId'))

    op.drop_table('projects')
    with op.batch_alter_table('experiments', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_experiments_ownerId'))

    op.drop_table('experiments')
    with op.batch_alter_table('auth_sessions', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_auth_sessions_userId'))

    op.drop_table('auth_sessions')
    with op.batch_alter_table('users', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_users_email'))

    op.drop_table('users')
    op.drop_table('models')
