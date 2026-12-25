import { useRef, useState, type DragEvent } from "react";
import { FileUp, UploadCloud, X } from "lucide-react";
import { Button } from "@/components/ui/Button";

export interface DropzoneProps {
  accept?: string;
  selectedFile: File | null;
  onFileSelect: (file: File) => void;
  onClear?: () => void;
  title?: string;
  description?: string;
  browseLabel?: string;
  disabled?: boolean;
  fileSizeText?: string;
  className?: string;
}

export function Dropzone({
  accept,
  selectedFile,
  onFileSelect,
  onClear,
  title = "Drag & drop a file here, or browse",
  description,
  browseLabel = "Choose File",
  disabled = false,
  fileSizeText,
  className = "",
}: DropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragActive, setDragActive] = useState(false);

  const handleDrop = (evt: DragEvent<HTMLDivElement>) => {
    evt.preventDefault();
    evt.stopPropagation();
    setDragActive(false);
    if (disabled) {
      return;
    }
    const file = evt.dataTransfer.files?.[0];
    if (file) {
      onFileSelect(file);
    }
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) {
          setDragActive(true);
        }
      }}
      onDragLeave={() => setDragActive(false)}
      onDrop={handleDrop}
      className={`aegis-glass-inset flex flex-col items-center justify-center rounded-2xl border-2 border-dashed px-4 py-6 text-center transition-all duration-200 ease-aegis ${
        dragActive
          ? "border-[#263C33] bg-[#DCE3DA]/55 shadow-ambient"
          : "border-[#557568]/35 hover:border-[#263C33]/55 hover:bg-[#F7F5EF]/75"
      } ${disabled ? "pointer-events-none opacity-60" : ""} ${className}`}
    >
      <div
        className={`aegis-glass-chip flex h-11 w-11 items-center justify-center rounded-full transition-transform duration-200 ${
          dragActive
            ? "scale-105 text-[#263C33]"
            : "text-[#557568]"
        }`}
      >
        <UploadCloud className="h-5 w-5" />
      </div>

      {selectedFile ? (
        <div className="aegis-glass-chip mt-3 inline-flex max-w-full items-center gap-2 rounded-full px-3 py-1 text-xs font-medium text-[#263C33]">
          <span className="truncate">{selectedFile.name}</span>
          {fileSizeText && (
            <span className="shrink-0 font-mono text-[11px] text-ink-3">
              {fileSizeText}
            </span>
          )}
          {onClear && (
            <button
              type="button"
              aria-label="Clear selected file"
              onClick={() => {
                if (inputRef.current) {
                  inputRef.current.value = "";
                }
                onClear();
              }}
              className="rounded-full p-0.5 text-ink-3 transition-colors hover:bg-surface-3 hover:text-ink"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      ) : (
        <p className="mt-3 text-xs font-medium text-ink">{title}</p>
      )}

      {description && (
        <p className="mt-1.5 max-w-xs text-[11px] leading-relaxed text-ink-2">
          {description}
        </p>
      )}

      <input
        ref={inputRef}
        type="file"
        accept={accept}
        aria-label={browseLabel}
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) {
            onFileSelect(f);
          }
        }}
        className="hidden"
      />
      <Button
        variant="secondary"
        size="sm"
        disabled={disabled}
        leftIcon={<FileUp className="h-3.5 w-3.5" />}
        onClick={() => inputRef.current?.click()}
        className="mt-3.5"
      >
        {browseLabel}
      </Button>
    </div>
  );
}
