from uuid import UUID

from fastapi import APIRouter, Request, Response, status

from learnwise.infrastructure.http_api.dependencies import (
    ReviewRepositoryDep,
    ReviewServiceDep,
)
from learnwise.infrastructure.http_api.dtos import (
    ErrorResponse,
    ReviewAccepted,
    ReviewResponse,
)
from learnwise.infrastructure.http_api.errors import ApiError

router = APIRouter(prefix="/reviews", tags=["reviews"])


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def request_review(
    request: Request, response: Response, service: ReviewServiceDep
) -> ReviewAccepted:
    """Start a review in the background and return at once.

    If a review is already queued or running, that review is returned instead.
    Follow the `Location` header to see what happened to it.
    """
    review = await service.request_review()
    response.headers["Location"] = str(request.url_for("get_review", review_id=review.id))
    return ReviewAccepted(review_id=review.id, status=review.status, stage=review.stage)


@router.get(
    "/{review_id}",
    name="get_review",
    responses={404: {"model": ErrorResponse, "description": "No review with this id"}},
)
async def get_review(review_id: UUID, reviews: ReviewRepositoryDep) -> ReviewResponse:
    """What happened to a review: its stage, the samples it judged, the candidate
    prompt, both scores and whether the candidate was promoted."""
    review = await reviews.get(review_id)
    if review is None:
        raise ApiError(status.HTTP_404_NOT_FOUND, "review_not_found", f"review {review_id} not found")
    return ReviewResponse.from_domain(review)
