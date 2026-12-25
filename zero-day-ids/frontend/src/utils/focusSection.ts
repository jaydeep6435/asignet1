export function focusSection(id: string) {
  requestAnimationFrame(() => {
    const section = document.getElementById(id);
    section?.focus({ preventScroll: true });
    section?.scrollIntoView({ block: "start" });
  });
}
