/** Open a conditionally mounted dialog without a second source of open state. */
export function modal(dialog: HTMLDialogElement) {
  const opener = document.activeElement;
  dialog.showModal();
  return { destroy() {
    if (!dialog.open) return; // Native dismissal already restored focus.
    dialog.close();
    // The framework can remove the dialog before cleanup, bypassing native focus return.
    if (document.activeElement === document.body && opener instanceof HTMLElement && opener.isConnected) opener.focus({ preventScroll: true });
  } };
}
