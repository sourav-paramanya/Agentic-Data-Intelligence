"""Bootstrap & sync endpoints (`POST /api/v1/sync`, `GET /api/v1/sync/status`)."""

from fastapi import APIRouter, BackgroundTasks, Query, Request, status

from app.api.schemas import SyncStatusResponse, SyncTriggerResponse

router = APIRouter(tags=["sync"])


@router.post(
    "/sync",
    response_model=SyncTriggerResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def trigger_sync(request: Request, background_tasks: BackgroundTasks) -> SyncTriggerResponse:
    sync_manager = request.app.state.sync_manager
    run_id = sync_manager.create_run()
    background_tasks.add_task(sync_manager.execute_sync, run_id)
    return SyncTriggerResponse(
        run_id=run_id,
        status="running",
        message="Bootstrap and sync started in background.",
    )


@router.get("/sync/status", response_model=SyncStatusResponse)
def get_sync_status(
    request: Request,
    run_id: str | None = Query(default=None),
) -> SyncStatusResponse:
    sync_manager = request.app.state.sync_manager
    status_obj = sync_manager.get_status(run_id=run_id)
    return SyncStatusResponse(**status_obj.model_dump())
