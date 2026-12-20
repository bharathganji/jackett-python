from typing import Any


def _apply_ratio_limit(args: dict[str, Any], ratio_limit: float) -> None:
    if ratio_limit == -2.0:
        args["seedRatioMode"] = 0
    elif ratio_limit <= 0.0:
        args["seedRatioMode"] = 2
    else:
        args["seedRatioMode"] = 1
        args["seedRatioLimit"] = ratio_limit


def _apply_seeding_time_limit(args: dict[str, Any], seeding_time_limit: int) -> None:
    if seeding_time_limit == -2:
        args["seedIdleMode"] = 0
    elif seeding_time_limit <= 0:
        args["seedIdleMode"] = 2
    else:
        args["seedIdleMode"] = 1
        args["seedIdleLimit"] = seeding_time_limit


def _apply_speed_limit(args: dict[str, Any], value: int, *, enabled_key: str, limit_key: str) -> None:
    if value <= 0:
        args[enabled_key] = False
    else:
        args[enabled_key] = True
        args[limit_key] = max(1, round(value / 1000))


def _build_transmission_limit_arguments(
    *,
    ratio_limit: float | None = None,
    seeding_time_limit: int | None = None,
    download_limit: int | None = None,
    upload_limit: int | None = None,
) -> dict[str, Any]:
    args: dict[str, Any] = {}
    if ratio_limit is not None:
        _apply_ratio_limit(args, ratio_limit)
    if seeding_time_limit is not None:
        _apply_seeding_time_limit(args, seeding_time_limit)
    if download_limit is not None:
        _apply_speed_limit(args, download_limit, enabled_key="downloadLimited", limit_key="downloadLimit")
    if upload_limit is not None:
        _apply_speed_limit(args, upload_limit, enabled_key="uploadLimited", limit_key="uploadLimit")
    return args
