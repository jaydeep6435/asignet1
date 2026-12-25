import type { ReactNode } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { Button } from "@/components/ui/Button";
import { Select } from "@/components/ui/Select";
import { Skeleton } from "@/components/ui/Skeleton";

export interface DataTableColumn<T> {
  key: string;
  header: ReactNode;
  render: (row: T, index: number) => ReactNode;
  align?: "left" | "right" | "center";
  className?: string;
  headerClassName?: string;
}

export interface DataTableProps<T> {
  columns: DataTableColumn<T>[];
  rows: T[];
  rowKey: (row: T, index: number) => string | number;
  onRowClick?: (row: T) => void;
  selectedRowKey?: string | number | null;
  loading?: boolean;
  skeletonRows?: number;
  emptyState?: ReactNode;
  dense?: boolean;
  stickyHeader?: boolean;
  className?: string;
}

const ALIGN_CLASSES: Record<"left" | "right" | "center", string> = {
  left: "text-left",
  right: "text-right",
  center: "text-center",
};

export function DataTable<T>({
  columns,
  rows,
  rowKey,
  onRowClick,
  selectedRowKey = null,
  loading = false,
  skeletonRows = 4,
  emptyState,
  dense = false,
  stickyHeader = false,
  className = "",
}: DataTableProps<T>) {
  if (loading && rows.length === 0) {
    return (
      <div className={`space-y-2 ${className}`}>
        {Array.from({ length: skeletonRows }).map((_, idx) => (
          <Skeleton key={idx} className={dense ? "h-9 rounded-panel" : "h-12 rounded-panel"} />
        ))}
      </div>
    );
  }

  if (!loading && rows.length === 0 && emptyState) {
    return <div className={className}>{emptyState}</div>;
  }

  const cellPad = dense ? "px-3 py-2" : "px-3.5 py-3";

  return (
    <div
      className={`aegis-glass-inset overflow-x-auto rounded-2xl ${className}`}
    >
      <table className="min-w-full divide-y divide-line/70 text-xs">
        <thead
          className={`bg-[#F7F5EF]/60 text-[11px] font-semibold uppercase tracking-[0.06em] text-ink-3 ${
            stickyHeader ? "sticky top-0 z-10 backdrop-blur-md" : ""
          }`}
        >
          <tr>
            {columns.map((col) => (
              <th
                key={col.key}
                className={`whitespace-nowrap px-3.5 py-2.5 ${ALIGN_CLASSES[col.align ?? "left"]} ${
                  col.headerClassName ?? ""
                }`}
              >
                {col.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-line/50 bg-transparent">
          {rows.map((row, idx) => {
            const key = rowKey(row, idx);
            const isSelected = selectedRowKey !== null && key === selectedRowKey;
            return (
              <tr
                key={key}
                onClick={onRowClick ? () => onRowClick(row) : undefined}
                className={`transition-colors duration-100 ${
                  onRowClick ? "cursor-pointer" : ""
                } ${
                  isSelected
                    ? "bg-primary-50/70"
                    : "hover:bg-surface-2/80"
                }`}
              >
                {columns.map((col) => (
                  <td
                    key={col.key}
                    className={`${cellPad} ${ALIGN_CLASSES[col.align ?? "left"]} ${
                      col.className ?? ""
                    }`}
                  >
                    {col.render(row, idx)}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export interface PaginationProps {
  offset: number;
  limit: number;
  total: number;
  currentCount: number;
  hasMore?: boolean;
  loading?: boolean;
  itemLabel?: string;
  pageSizes?: number[];
  onPageChange: (nextOffset: number) => void;
  onLimitChange?: (nextLimit: number) => void;
  className?: string;
}

export function Pagination({
  offset,
  limit,
  total,
  currentCount,
  hasMore,
  loading = false,
  itemLabel = "items",
  pageSizes,
  onPageChange,
  onLimitChange,
  className = "",
}: PaginationProps) {
  const canGoNext = hasMore !== undefined ? hasMore : offset + currentCount < total;
  const start = total === 0 || currentCount === 0 ? 0 : offset + 1;
  const end = offset + currentCount;

  return (
    <div
      className={`flex flex-wrap items-center justify-between gap-3 text-xs text-ink-2 ${className}`}
    >
      <p>
        Showing{" "}
        <span className="font-mono font-semibold text-ink tabular-nums">
          {start}–{end}
        </span>{" "}
        of{" "}
        <span className="font-mono font-semibold text-ink tabular-nums">
          {total.toLocaleString()}
        </span>{" "}
        {itemLabel}
      </p>

      <div className="flex flex-wrap items-center gap-2">
        {pageSizes && onLimitChange && (
          <div className="w-[104px]">
            <Select
              size="sm"
              ariaLabel="Rows per page"
              value={String(limit)}
              onChange={(v) => onLimitChange(Number(v))}
              options={pageSizes.map((s) => ({
                value: String(s),
                label: `${s} / page`,
              }))}
            />
          </div>
        )}
        <Button
          variant="secondary"
          size="sm"
          disabled={offset === 0 || loading}
          leftIcon={<ChevronLeft className="h-3.5 w-3.5" />}
          onClick={() => onPageChange(Math.max(0, offset - limit))}
        >
          Previous
        </Button>
        <Button
          variant="secondary"
          size="sm"
          disabled={!canGoNext || loading}
          rightIcon={<ChevronRight className="h-3.5 w-3.5" />}
          onClick={() => onPageChange(offset + limit)}
        >
          Next
        </Button>
      </div>
    </div>
  );
}
