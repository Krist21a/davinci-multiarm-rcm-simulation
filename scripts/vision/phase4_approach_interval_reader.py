"""Shadow classification only. No motion command or overrides for physical limits."""
import phase4_global_uncertainty as interval


def approaching(previous,current,radii):
    if previous is None:
        return False
    before = interval.screen(previous,radii)['labels']['combined']
    interval.screen(current,radii)
    return before=='inward' and all(
        current[k] is not None and previous[k] is not None and current[k]<previous[k]
        for k in interval.SOURCES)


def classify(previous,current,radii,radius):
    """Test the history-specific interval only at an unresolved, directly quiet endpoint."""
    source = interval.screen(current,radii)
    original = source['labels']['combined']
    returning = approaching(previous,current,radii)
    direct = all(interval.direction(current[k])=='quiet' for k in interval.SOURCES)
    candidate = original==interval.UNKNOWN and returning and direct and radius is not None
    primary = current[interval.PRIMARY]
    bound = interval.endpoints(primary,radius) if candidate else None
    new = bool(candidate and bound['state']=='quiet')
    return dict(original=original,returning=returning,direct=direct,bound=bound,
                shadow='quiet' if new else original,changed=new,authority=False)
