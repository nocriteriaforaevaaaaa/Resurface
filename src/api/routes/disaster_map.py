from fastapi import APIRouter, Query

from src.api.disaster_map import DISTRICT_NAME_MAP, resolve_districts

router = APIRouter(prefix="/disaster-map", tags=["disaster map"])


@router.get("/resolve")
def resolve_location(location: str = Query(default="")) -> dict[str, object] | None:
    return resolve_districts(location)


@router.get("/name-mappings")
def name_mappings() -> dict[str, str]:
    return DISTRICT_NAME_MAP
