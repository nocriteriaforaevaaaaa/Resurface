from fastapi import APIRouter, Query

from src.api.disaster_map import DISTRICT_NAME_MAP, resolve_districts

router = APIRouter(prefix="/disaster-map", tags=["disaster map"])


@router.get("/resolve")
def resolve_location(
    location: str = Query(default=""),
    province: bool = Query(default=False, description="Resolve a province name to all its districts"),
) -> dict[str, object] | None:
    return resolve_districts(location, allow_province=province)


@router.get("/name-mappings")
def name_mappings() -> dict[str, str]:
    return DISTRICT_NAME_MAP
