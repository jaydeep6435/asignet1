const DATASET_DELETED_EVENT = "aegisnet:dataset-deleted";
const DATASET_SYNC_CHANNEL = "aegisnet_dataset_sync";

interface DatasetDeletedDetail {
  datasetId: number;
}

export function emitDatasetDeleted(datasetId: number): void {
  if (typeof window !== "undefined") {
    window.dispatchEvent(
      new CustomEvent<DatasetDeletedDetail>(DATASET_DELETED_EVENT, {
        detail: { datasetId },
      })
    );
  }
  if (typeof BroadcastChannel !== "undefined") {
    try {
      const channel = new BroadcastChannel(DATASET_SYNC_CHANNEL);
      channel.postMessage({ type: "dataset-deleted", datasetId });
      channel.close();
    } catch {
      // BroadcastChannel may be unavailable in restricted contexts.
    }
  }
}

export function subscribeDatasetDeleted(
  onDeleted: (datasetId: number) => void
): () => void {
  const handleWindowEvent = (evt: Event) => {
    const custom = evt as CustomEvent<DatasetDeletedDetail>;
    if (typeof custom.detail?.datasetId === "number") {
      onDeleted(custom.detail.datasetId);
    }
  };

  if (typeof window !== "undefined") {
    window.addEventListener(DATASET_DELETED_EVENT, handleWindowEvent);
  }

  let channel: BroadcastChannel | null = null;
  if (typeof BroadcastChannel !== "undefined") {
    try {
      channel = new BroadcastChannel(DATASET_SYNC_CHANNEL);
      channel.onmessage = (evt: MessageEvent<{ type?: string; datasetId?: number }>) => {
        if (evt.data?.type === "dataset-deleted" && typeof evt.data.datasetId === "number") {
          onDeleted(evt.data.datasetId);
        }
      };
    } catch {
      channel = null;
    }
  }

  return () => {
    if (typeof window !== "undefined") {
      window.removeEventListener(DATASET_DELETED_EVENT, handleWindowEvent);
    }
    if (channel) {
      channel.close();
    }
  };
}
