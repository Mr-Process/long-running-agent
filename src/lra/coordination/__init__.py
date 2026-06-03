"""Coordination: how agents hand off work and avoid stepping on each other.

Agents coordinate through typed artifacts, not chatter (free-form inter-agent chat is the top
multi-agent failure mode). Work flows down as a ``TaskContract`` (a ``Ticket``); writes are kept
conflict-free by a ``FileOwnershipMap`` enforced at the git layer (declare-then-enforce).
"""

from lra.coordination.blackboard import Blackboard, BoardEntry
from lra.coordination.decision_log import DecisionLog
from lra.coordination.ownership import (
    LEAD,
    FileOwnershipMap,
    LeaseRequest,
    OwnershipViolation,
)
from lra.coordination.ticket import TaskContract, Ticket, TicketStatus

__all__ = [
    "LEAD",
    "Blackboard",
    "BoardEntry",
    "DecisionLog",
    "FileOwnershipMap",
    "LeaseRequest",
    "OwnershipViolation",
    "TaskContract",
    "Ticket",
    "TicketStatus",
]
