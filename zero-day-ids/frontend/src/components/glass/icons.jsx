import React from 'react';

export function HomeIcon() {
  return <svg viewBox="0 0 28 28" fill="currentColor" aria-hidden="true">
    <path d="M.8 12.2 12.5 2.3a2.3 2.3 0 0 1 3 0l5.1 4.3V4.9q0-.8.8-.8h1.7q.8 0 .8.8v4.5l3.3 2.8a1.1 1.1 0 0 1-1.4 1.7L14.6 4.4q-.6-.5-1.2 0L2.2 13.9a1.1 1.1 0 0 1-1.4-1.7Z"/>
    <path d="M4.1 13.9 13.3 6q.7-.6 1.4 0l9.2 7.9v9.8q0 2-2 2H6.1q-2 0-2-2Zm6.8 10.4h6.2v-7.1q0-1-1-1h-4.2q-1 0-1 1Z" fillRule="evenodd"/>
  </svg>;
}
export function CaptureIcon() {
  return <svg viewBox="0 0 28 28" fill="currentColor" aria-hidden="true">
    <path d="M16.7 1.8c.8-1 1.9-.5 1.5.8l-3.1 9.1h5.6c1.2 0 1.5.8.8 1.7L11.2 26.3c-.8 1-1.9.5-1.5-.8l3.1-9.1H7.2c-1.1 0-1.4-.9-.7-1.8Z"/>
  </svg>;
}
export function ProfileIcon() {
  return <svg viewBox="0 0 28 28" fill="currentColor" aria-hidden="true">
    <path fillRule="evenodd" d="M25.9 14a11.9 11.9 0 1 1-23.8 0 11.9 11.9 0 1 1 23.8 0ZM14 7a4 4.35 0 1 0 0 8.7A4 4.35 0 1 0 14 7Zm0 10.8c-3.7 0-6.3 1.6-7.1 3.3a10.05 10.05 0 0 0 14.2 0c-.8-1.7-3.4-3.3-7.1-3.3Z"/>
  </svg>;
}
export function ComposeIcon() {
  return <svg viewBox="0 0 28 28" fill="currentColor" aria-hidden="true">
    <path d="M18.5 5.6H7.4q-3.5 0-3.5 3.5v11.7q0 3.5 3.5 3.5h11.7q3.5 0 3.5-3.5V9.7" stroke="currentColor" strokeLinecap="round" strokeWidth="1.85" fill="none"/>
    <path d="m11 16.9 1.1-2.7 10.6-10.6 1.8 1.8L13.9 16l-2.7 1.1q-.4.1-.2-.2ZM23.5 2.8l.8-.8a1.28 1.28 0 0 1 1.8 1.8l-.8.8Z"/>
  </svg>;
}

export const defaultItems = [
  { id: 'home', label: 'Home', icon: HomeIcon, href: '#home' },
  { id: 'capture', label: 'Capture', icon: CaptureIcon, href: '#capture' },
  { id: 'profile', label: 'Profile', icon: ProfileIcon, href: '#profile' },
];
export const defaultShortcut = { id: 'compose', label: 'Compose', icon: ComposeIcon, href: '#compose' };
