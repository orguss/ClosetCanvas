"""One visit: what was chosen when it started, and how far it has got."""

from dataclasses import dataclass

from closet_canvas.recommendation.domain.settling import SessionProgress

LOWEST_SURVEY_SCORE = 1
HIGHEST_SURVEY_SCORE = 5


@dataclass(frozen=True, slots=True)
class Session:
    session_id: str
    arm: str
    display_order: str
    # Fixed at the start: what one policy learned means nothing to another.
    policy_name: str
    department: str | None = None
    # None when the session started without onboarding.
    onboarding_template: tuple[str, ...] | None = None
    onboarding_picks: tuple[str, ...] | None = None
    progress: SessionProgress = SessionProgress()
    # The user has finished. A session at the round cap is stopped but not yet ended.
    ended: bool = False

    @property
    def needs_onboarding(self) -> bool:
        return self.onboarding_template is not None and self.onboarding_picks is None
