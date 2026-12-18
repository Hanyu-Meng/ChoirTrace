"""E1 admission rules for two supervised CUDA processes. Memory units are MiB."""
import math

_MIN_FREE = 16384
_RESERVE = 4096
_QUANTUM = 256
_MIN_CAP = 6144
_TARGET = 7168
_MAX_CAP = 12288


def _positive(number):
    if type(number) not in (int, float) or not 0 < number < math.inf:
        raise ValueError("expected a finite positive measurement")


def _pair(values):
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError("expected two lane measurements")
    for value in values:
        _positive(value)


def _check_free(free):
    if type(free) is not int or free < _MIN_FREE:
        raise ValueError("each launch requires 16384 MiB free")


def _bounds(reserved, measured):
    _pair(reserved)
    _pair(measured)
    required, extra = [], []
    for peak, pid in zip(reserved, measured):
        if pid < peak or peak > _MAX_CAP:
            raise ValueError("inconsistent peak measurements or excessive VRAM")
        # 20% allocator headroom, at least 512 MiB, rounded up.
        need = _QUANTUM * math.ceil(max(peak * 1.2, peak + 512) / _QUANTUM)
        if need > _MAX_CAP:
            raise ValueError("allocator headroom would exceed the single-job cap")
        required.append(max(_MIN_CAP, need))
        extra.append(max(1024, math.ceil(pid - peak)))
    return required, extra


def caps(reserved_mib: list[float], pid_peak_mib: list[float], free_mib: int) -> list[int]:
    """Return allocator caps, leaving the service and both CUDA contexts room."""
    _check_free(free_mib)
    result, extra = _bounds(reserved_mib, pid_peak_mib)
    spare = free_mib - _RESERVE - sum(extra) - sum(result)
    if spare < 0:
        raise ValueError("pair would consume the service reserve")
    while spare >= _QUANTUM and min(result) < _TARGET:
        lane = result.index(min(result))
        result[lane] += _QUANTUM
        spare -= _QUANTUM
    return result


def admit_second(free_mib: int, first_pid_mib: int, caps_mib: list[int],
                 reserved_mib: list[float], pid_peak_mib: list[float]) -> None:
    """Recheck a running first lane and the second immediately before launch."""
    _check_free(free_mib)
    _pair(caps_mib)
    need, extra = _bounds(reserved_mib, pid_peak_mib)
    for cap, floor in zip(caps_mib, need):
        if type(cap) is not int or cap % _QUANTUM or not floor <= cap <= _MAX_CAP:
            raise ValueError("invalid allocator cap")
    first_limit = caps_mib[0] + extra[0]
    if type(first_pid_mib) is not int or not 0 < first_pid_mib <= first_limit:
        raise ValueError("invalid first process usage or envelope exceeded")
    # The device's current free count already excludes the first process.
    growth = first_limit - first_pid_mib
    if free_mib < growth + caps_mib[1] + extra[1] + _RESERVE:
        raise ValueError("second launch leaves insufficient growth or service reserve")


def faster(solo_seconds: list[float], parallel_seconds: float) -> bool:
    """Use the pair's elapsed wall time and require at least a 5% saving."""
    _pair(solo_seconds)
    _positive(parallel_seconds)
    total = sum(solo_seconds)
    _positive(total)
    return parallel_seconds <= 0.95 * total
