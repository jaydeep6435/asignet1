/**
 * Format an ISO UTC timestamp into a concise local display string.
 */
export function formatTimestamp(isoString: string | null | undefined): string {
  if (!isoString) {
    return "—";
  }

  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) {
    return isoString;
  }

  return parsed.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}
