"""Resolve supported meeting dates in an explicitly supplied user timezone."""
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import re
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class DateRange:
    start: date
    end: date  # exclusive

    def utc_bounds(self, zone):
        tz = ZoneInfo(zone)
        return tuple(datetime.combine(day, datetime.min.time(), tz).astimezone(timezone.utc).isoformat()
                     for day in (self.start, self.end))


def resolve_date(question, zone, now=None):
    if now is not None and (now.tzinfo is None or now.utcoffset() is None):
        raise ValueError("Date resolution requires an aware current time")
    local = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo(zone)).date()
    text = question.casefold()
    relative = [phrase for phrase in ("last week", "this week", "today", "yesterday") if phrase in text]
    if len(relative) > 1:
        raise ValueError("Please select one relative date range")
    iso = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)
    if iso and relative:
        raise ValueError("Please select one explicit or relative meeting date")
    if len(set(iso)) > 1:
        raise ValueError("Please select one date or a supported relative date range")
    if iso:
        day = date.fromisoformat(iso[0])
        return DateRange(day, day + timedelta(days=1))
    months = {name: index for index, name in enumerate(
        ("january", "february", "march", "april", "may", "june",
         "july", "august", "september", "october", "november", "december"), 1)}
    months.update({name[:3]: index for name, index in list(months.items())})
    months["sept"] = 9
    month_matches = re.findall(
        r"\b(" + "|".join(months) + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b", text)
    reversed_matches = re.findall(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(months) + r")(?:\s+(\d{4}))?\b", text)
    month_matches.extend((month, day, year) for day, month, year in reversed_matches)
    if len(month_matches) > 1:
        raise ValueError("Please select one meeting date")
    if month_matches:
        month, day, year = month_matches[0]
        day = date(int(year) if year else local.year, months[month], int(day))
        return DateRange(day, day + timedelta(days=1))
    if "last week" in text:
        monday = local - timedelta(days=local.weekday())
        return DateRange(monday - timedelta(days=7), monday)
    if "this week" in text:
        monday = local - timedelta(days=local.weekday())
        return DateRange(monday, monday + timedelta(days=7))
    if "yesterday" in text:
        return DateRange(local - timedelta(days=1), local)
    if "today" in text:
        return DateRange(local, local + timedelta(days=1))
    if any(re.search(r"\b" + name + r"\b", text) for name in months if name != "may") or re.search(
            r"\b(?:in|during|from) may\b|\bmay meeting\b", text):
        raise ValueError("Please include the day and year for the meeting date")
    if re.search(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
                 r"last month|next week|last meeting|\d{1,2}/\d{1,2})\b", text):
        raise ValueError("Please specify an ISO date or choose a meeting")
    return None
