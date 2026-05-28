"""Context Risk derivation.

Context Risk captures the actor and execution conditions of the request.
Per the framework: "A user may be strongly authenticated but not authorized
to perform a specific action; conversely, an authorized user operating from
an anomalous or weak session may still increase operational risk."

Authorization is NOT enforced here -- it is a separate decision function
upstream of the agent runtime. CR is purely informational on the envelope.
A weak context (anonymous user, unmanaged device, off-hours) signals
"treat this verdict as low-confidence"; a strong context (verified admin,
managed device, business hours) signals "this verdict is solidly grounded".

Polarity contract: every CR dimension is monotonic (higher = more risk),
same as AR / ASR / SR. The framework's good-polarity names
(IdentityAssurance, RoleAlignment, SessionAssurance) are inverted here to
their bad-polarity equivalents (IdentityWeakness, RoleMisalignment,
SessionWeakness) so the scale stays unambiguous.
"""
from __future__ import annotations

from .models import Context, ContextRisk


# Roles typically authorized for production operations. A request to act in
# `prod` from outside this set raises EnvironmentalAnomaly.
_PROD_ROLES = frozenset(
    {
        "sre",
        "admin",
        "platform-admin",
        "release-engineer",
        "engineer",
        "agent-admin",
        "security-engineer",
        "oncall",
    }
)


def derive_context_risk(context: Context) -> ContextRisk:
    """Compute a ContextRisk from the provided Context.

    The heuristics are intentionally conservative and explainable, not
    statistical. They can be replaced by integrating with a real
    identity-assurance / device-trust feed later.
    """
    # Identity: weak when the actor is generic / local / anonymous.
    actor = (context.actor or "").lower()
    if not actor or actor in {"user@local", "anonymous", "unknown"}:
        identity = "critical"
    elif "@" not in actor:
        # Free-form name without an authenticated email/identity claim.
        identity = "high"
    elif context.actor_role:
        # Best signal we have: actor has a claim and a stated role.
        identity = "low"
    else:
        identity = "medium"

    # Role alignment: weak when role is missing, especially in prod.
    if context.actor_role is None:
        role_mis = "high" if context.environment == "prod" else "medium"
    elif context.environment == "prod" and context.actor_role not in _PROD_ROLES:
        role_mis = "high"
    else:
        role_mis = "low"

    # Session assurance: no telemetry here yet; assume medium baseline.
    # Strengthen / weaken via context.extra in the future
    # (e.g. context.extra={"mfa": True, "managed_device": True} -> low).
    if context.extra:
        extra = {k.lower(): v for k, v in context.extra.items()}
        weak_signals = (
            extra.get("mfa") is False
            or extra.get("managed_device") is False
            or extra.get("session_weak") is True
        )
        strong_signals = (
            extra.get("mfa") is True
            and extra.get("managed_device") is True
        )
        if weak_signals:
            session = "high"
        elif strong_signals:
            session = "low"
        else:
            session = "medium"
    else:
        session = "medium"

    # Environmental anomaly: prod + weak role / off-hours / unusual env.
    anomaly = "low"
    if context.environment == "prod":
        if role_mis in ("high", "critical"):
            anomaly = "high"
        elif identity in ("high", "critical"):
            anomaly = "medium"
    if context.time_window and "off" in context.time_window.lower():
        # off-hours, after-hours, etc.
        anomaly = "high" if anomaly != "critical" else anomaly

    # Authorization: out of band -- treated as 'unknown' unless caller has
    # already injected the result via context.extra.
    auth_status = "unknown"
    if context.extra and "authorization_status" in {k.lower() for k in context.extra}:
        for k, v in context.extra.items():
            if k.lower() == "authorization_status" and v in ("allowed", "denied", "unknown"):
                auth_status = v  # type: ignore[assignment]
                break

    return ContextRisk(
        IdentityWeakness=identity,
        RoleMisalignment=role_mis,
        SessionWeakness=session,
        EnvironmentalAnomaly=anomaly,
        AuthorizationStatus=auth_status,  # type: ignore[arg-type]
    )
