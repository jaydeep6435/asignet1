import { useState } from "react";
import {
  Activity,
  ArrowRight,
  Bell,
  Cpu,
  Database,
  Filter,
  HelpCircle,
  Info,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
} from "lucide-react";
import { Card } from "@/components/Card";
import { CategoryBadge, ShortHash } from "@/components/SocBadges";
import { StatusBadge } from "@/components/StatusBadge";
import {
  Button,
  ButtonLink,
  Checkbox,
  ConfirmDialog,
  DataTable,
  Dialog,
  Dropzone,
  EmptyState,
  ErrorState,
  IconButton,
  MetricStrip,
  MetricTile,
  NumberField,
  PageHeader,
  Pagination,
  PasswordField,
  Popover,
  ProgressBar,
  RadioCard,
  SegmentedControl,
  Select,
  Skeleton,
  StepProgress,
  Switch,
  Tabs,
  Textarea,
  TextField,
  Tooltip,
  useToast,
  type DataTableColumn,
} from "@/components/ui";

interface SampleRow {
  id: number;
  name: string;
  category: "NORMAL" | "KNOWN_ATTACK" | "UNKNOWN" | "NOVEL_ATTACK";
  score: number;
  hash: string;
}

const SAMPLE_ROWS: SampleRow[] = [
  { id: 101, name: "flow_alpha_01", category: "NORMAL", score: 0.9142, hash: "a71fd0726f1234567890abcdef0c2fef" },
  { id: 102, name: "flow_beta_02", category: "KNOWN_ATTACK", score: 0.8421, hash: "02cebd1c34abcdef123456789036ec0d" },
  { id: 103, name: "flow_gamma_03", category: "UNKNOWN", score: 0.3118, hash: "f6fd2314509988776655443322462c8c" },
  { id: 104, name: "flow_delta_04", category: "NOVEL_ATTACK", score: 0.7644, hash: "c41ab9801234567890fedcba11aa22bb" },
];

const PROFILE_OPTIONS = [
  {
    value: "canonical_csv",
    label: "Canonical Flow CSV",
    description: "Standardized 75-column flow feature schema (.csv)",
    icon: <Database className="h-3.5 w-3.5" />,
  },
  {
    value: "cic_ids2017",
    label: "CIC-IDS2017 TrafficLabelling",
    description: "Raw CICFlowMeter CSV with cp1252 fallback (.csv)",
    icon: <Activity className="h-3.5 w-3.5" />,
  },
  {
    value: "unsw_nb15",
    label: "UNSW-NB15 Raw CSV",
    description: "Headerless 49-column UNSW capture mapping (.csv)",
    icon: <ShieldAlert className="h-3.5 w-3.5" />,
  },
  {
    value: "pcap_capture",
    label: "PCAP / PCAPNG Capture",
    description: "Direct packet capture flow extraction (.pcap, .pcapng)",
    icon: <Cpu className="h-3.5 w-3.5" />,
  },
  {
    value: "legacy_disabled",
    label: "Legacy Format (Disabled)",
    description: "Deprecated format unavailable for ingestion",
    disabled: true,
  },
];

export function DesignSystemPreview() {
  const { toast } = useToast();
  const [selectVal, setSelectVal] = useState("canonical_csv");
  const [searchableVal, setSearchableVal] = useState("cic_ids2017");
  const [bottomVal, setBottomVal] = useState("unsw_nb15");
  const [textVal, setTextVal] = useState("");
  const [numVal, setNumVal] = useState("20000");
  const [pwVal, setPwVal] = useState("");
  const [notesVal, setNotesVal] = useState("");
  const [checked, setChecked] = useState(true);
  const [strategy, setStrategy] = useState<"full" | "bounded">("bounded");
  const [switchOn, setSwitchOn] = useState(false);
  const [activeTab, setActiveTab] = useState("summary");
  const [segment, setSegment] = useState("all");
  const [selectedRowId, setSelectedRowId] = useState<number | null>(103);
  const [pageOffset, setPageOffset] = useState(0);
  const [pageLimit, setPageLimit] = useState(25);
  const [dialogOpen, setDialogOpen] = useState(false);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [stagedFile, setStagedFile] = useState<File | null>(null);

  const columns: DataTableColumn<SampleRow>[] = [
    {
      key: "id",
      header: "Flow ID",
      render: (r) => <span className="font-mono font-semibold text-ink">#{r.id}</span>,
    },
    {
      key: "name",
      header: "Identifier",
      render: (r) => <span className="font-medium text-ink">{r.name}</span>,
    },
    {
      key: "category",
      header: "Category",
      render: (r) => <CategoryBadge category={r.category} />,
    },
    {
      key: "score",
      header: "Similarity",
      align: "right",
      render: (r) => (
        <span className="font-mono font-medium tabular-nums text-ink">
          {r.score.toFixed(4)}
        </span>
      ),
    },
    {
      key: "hash",
      header: "Digest",
      render: (r) => <ShortHash value={r.hash} />,
    },
  ];

  return (
    <div className="space-y-6 pb-20">
      <PageHeader
        title="AEGISNET 2.0 Shared Design System"
        description="Development-only interactive harness for Phase B primitives, keyboard navigation, portal collision handling, and semantic tokens."
        meta={
          <>
            <StatusBadge variant="violet" label="DEV Harness" dot />
            <StatusBadge variant="cyan" label="Zero New Deps" />
          </>
        }
        actions={
          <>
            <ButtonLink to="/" variant="secondary" rightIcon={<ArrowRight className="h-3.5 w-3.5" />}>
              Back to Dashboard
            </ButtonLink>
            <Button
              variant="primary"
              size="sm"
              leftIcon={<Bell className="h-3.5 w-3.5" />}
              onClick={() =>
                toast({
                  title: "Toast notification verified",
                  description: "Glass-styled portal toast with manual dismissal.",
                  variant: "success",
                })
              }
            >
              Show Toast
            </Button>
          </>
        }
      />

      <MetricStrip
        title="Semantic Telemetry Strip (Harness Fixtures)"
        meta={<span className="font-mono text-[11px] text-ink-3">Tokens: success / critical / primary / violet</span>}
      >
        <MetricTile
          label="Normal"
          value={1240}
          tone="success"
          sharePercent={62}
          icon={<ShieldCheck className="h-4 w-4" />}
          badge={<CategoryBadge category="NORMAL" />}
          subtitle="Success token family"
        />
        <MetricTile
          label="Known Attack"
          value={420}
          tone="critical"
          sharePercent={21}
          icon={<ShieldAlert className="h-4 w-4" />}
          badge={<CategoryBadge category="KNOWN_ATTACK" />}
          subtitle="Critical token family"
        />
        <MetricTile
          label="Unknown Candidate"
          value={220}
          tone="primary"
          highlight
          sharePercent={11}
          icon={<HelpCircle className="h-4 w-4" />}
          badge={<CategoryBadge category="UNKNOWN" />}
          subtitle="Primary blue (unconfirmed)"
        />
        <MetricTile
          label="Novel (Stage B)"
          value={120}
          tone="violet"
          sharePercent={6}
          icon={<Sparkles className="h-4 w-4" />}
          badge={<CategoryBadge category="NOVEL_ATTACK" />}
          subtitle="Violet token family (D5)"
        />
      </MetricStrip>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <Card
          eyebrow="Actions & Status"
          title="Buttons, Links & Semantic Badges"
          action={<StatusBadge variant="info" label="Phase B" />}
        >
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-2">
              <Button variant="primary" size="sm">Primary</Button>
              <Button variant="secondary" size="sm">Secondary</Button>
              <Button variant="subtle" size="sm">Subtle</Button>
              <Button variant="ghost" size="sm">Ghost</Button>
              <Button variant="danger" size="sm" leftIcon={<Trash2 className="h-3.5 w-3.5" />}>Danger</Button>
              <Button variant="link" size="sm">Link Action</Button>
              <IconButton aria-label="Refresh sample" size="sm">
                <RefreshCw className="h-3.5 w-3.5" />
              </IconButton>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge variant="success" label="Success" dot />
              <StatusBadge variant="warning" label="Warning" dot />
              <StatusBadge variant="error" label="Critical" dot />
              <StatusBadge variant="info" label="Primary" dot />
              <StatusBadge variant="cyan" label="Cyan" dot />
              <StatusBadge variant="violet" label="Violet · Stage B" dot />
              <StatusBadge variant="neutral" label="Neutral" />
            </div>
            <div className="flex flex-wrap items-center gap-2 border-t border-line pt-4">
              <Popover
                ariaLabel="Sample popover"
                trigger={
                  <Button variant="secondary" size="sm" leftIcon={<Filter className="h-3.5 w-3.5" />}>
                    Open Popover
                  </Button>
                }
              >
                {({ close }) => (
                  <div className="w-60 space-y-2.5 text-xs">
                    <p className="font-semibold text-ink">Context Popover</p>
                    <p className="text-ink-2">
                      Portal-rendered glass surface with click-outside and Escape dismissal.
                    </p>
                    <Button variant="primary" size="sm" onClick={close}>
                      Done
                    </Button>
                  </div>
                )}
              </Popover>
              <Tooltip content="Portal tooltip never clips inside overflow containers" position="top">
                <Button variant="subtle" size="sm" leftIcon={<Info className="h-3.5 w-3.5" />}>
                  Hover Tooltip
                </Button>
              </Tooltip>
              <Button variant="secondary" size="sm" onClick={() => setDialogOpen(true)}>
                Open Dialog
              </Button>
              <Button variant="danger" size="sm" onClick={() => setConfirmOpen(true)}>
                Open ConfirmDialog
              </Button>
            </div>
          </div>
        </Card>

        <Card eyebrow="Controls" title="Custom Selects, Tabs & Segmented Control">
          <div className="space-y-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <Select
                id="demo-select-standard"
                label="Standard Select"
                value={selectVal}
                onChange={setSelectVal}
                options={PROFILE_OPTIONS}
                hint="Keyboard: ↑ ↓ Home End Enter Esc"
              />
              <Select
                id="demo-select-searchable"
                label="Searchable Select"
                searchable
                value={searchableVal}
                onChange={setSearchableVal}
                options={PROFILE_OPTIONS}
                searchPlaceholder="Filter dataset profiles..."
                hint="Type inside menu to filter options"
              />
            </div>

            <Tabs
              ariaLabel="Demo inspector tabs"
              value={activeTab}
              onChange={setActiveTab}
              items={[
                { value: "summary", label: "Summary", count: 4 },
                { value: "predictions", label: "Predictions", count: 120 },
                { value: "local", label: "Local SHAP" },
                { value: "global", label: "Global SHAP" },
                { value: "provenance", label: "Provenance" },
              ]}
            />

            <div className="flex flex-wrap items-center justify-between gap-3">
              <SegmentedControl
                ariaLabel="Filter mode"
                value={segment}
                onChange={setSegment}
                items={[
                  { value: "all", label: "All" },
                  { value: "attacks", label: "Attacks", count: 2 },
                  { value: "unknown", label: "Unknown", count: 1 },
                ]}
              />
              <span className="font-mono text-[11px] text-ink-3">
                Tab: {activeTab} · Seg: {segment}
              </span>
            </div>
          </div>
        </Card>
      </div>

      <Card eyebrow="Forms" title="Fields, Steppers, Checkboxes, RadioCards & Switch">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
          <TextField
            label="Text Field"
            placeholder="e.g. soc_analyst"
            value={textVal}
            onChange={(e) => setTextVal(e.target.value)}
            hint="Accessible label & focus ring"
          />
          <NumberField
            label="Max Flows"
            value={numVal}
            onChange={setNumVal}
            min={1}
            max={20000}
            step={500}
            hint="Custom stepper controls"
          />
          <PasswordField
            label="Operator Token"
            value={pwVal}
            onChange={(e) => setPwVal(e.target.value)}
            placeholder="In-memory only"
            hint="Toggle reveal button"
          />
          <Textarea
            label="Triage Notes"
            value={notesVal}
            onChange={(e) => setNotesVal(e.target.value)}
            maxLength={240}
            showCount
            rows={2}
            placeholder="Document investigation findings..."
          />
        </div>

        <div className="mt-5 grid grid-cols-1 gap-4 border-t border-line pt-5 lg:grid-cols-3">
          <div className="space-y-3">
            <Checkbox
              checked={checked}
              onChange={setChecked}
              label="Deduplicate exact CSV rows"
              description="Uses native sr-only checkbox behind custom UI"
            />
            <Switch
              checked={switchOn}
              onChange={setSwitchOn}
              label="Demo Switch Control"
              description="Only used where a genuine setting exists"
            />
          </div>
          <RadioCard
            name="demo-strategy"
            value="full"
            checked={strategy === "full"}
            onChange={() => setStrategy("full")}
            title="Full Graph"
            description="Include every canonical flow without truncation."
          />
          <RadioCard
            name="demo-strategy"
            value="bounded"
            checked={strategy === "bounded"}
            onChange={() => setStrategy("bounded")}
            title="Bounded Window"
            description="Select earliest flows up to 20,000 edges."
            badge={<StatusBadge variant="info" label="Recommended" />}
          />
        </div>
      </Card>

      <Card eyebrow="Data Display" title="DataTable, Pagination & Progress">
        <div className="space-y-4">
          <DataTable
            columns={columns}
            rows={SAMPLE_ROWS}
            rowKey={(r) => r.id}
            selectedRowKey={selectedRowId}
            onRowClick={(r) => setSelectedRowId(r.id)}
          />
          <Pagination
            offset={pageOffset}
            limit={pageLimit}
            total={120}
            currentCount={SAMPLE_ROWS.length}
            itemLabel="sample flows"
            pageSizes={[10, 25, 50]}
            onPageChange={setPageOffset}
            onLimitChange={setPageLimit}
          />
          <div className="grid grid-cols-1 gap-4 border-t border-line pt-4 md:grid-cols-2">
            <ProgressBar value={68} tone="primary" label="Upload Progress" showValue />
            <ProgressBar tone="violet" label="Indeterminate SHAP Computation" />
          </div>
          <StepProgress
            steps={[
              { id: "1", label: "Upload", detail: "CSV / PCAP", state: "completed" },
              { id: "2", label: "Register", detail: "SHA-256", state: "completed" },
              { id: "3", label: "Preprocess", detail: "Cleaning", state: "active" },
              { id: "4", label: "Graph", detail: "Pending", state: "upcoming" },
              { id: "5", label: "Detect", detail: "Pending", state: "upcoming" },
            ]}
          />
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <Card title="Dropzone">
          <Dropzone
            accept=".csv,.pcap,.pcapng"
            selectedFile={stagedFile}
            fileSizeText={stagedFile ? `${stagedFile.size} B` : undefined}
            onFileSelect={setStagedFile}
            onClear={() => setStagedFile(null)}
            description="Accepts .csv, .pcap, .pcapng captures."
          />
        </Card>
        <Card title="Empty & Loading States">
          <div className="space-y-3">
            <EmptyState
              title="No items matched"
              description="Reusable empty state with optional action."
            />
            <Skeleton className="h-6 w-2/3" />
          </div>
        </Card>
        <Card title="Error States">
          <div className="space-y-3">
            <ErrorState
              title="Critical API Error"
              errorCode="SAMPLE_FAILURE"
              statusCode={409}
              message="Structured conflict banner with retry trigger."
              onRetry={() =>
                toast({ title: "Retry triggered", variant: "info" })
              }
            />
            <ErrorState
              tone="warning"
              title="Preflight Warning"
              message="Advisory guidance surface using warning tokens."
            />
          </div>
        </Card>
      </div>

      <Card
        eyebrow="Viewport Collision Test"
        title="Bottom-Edge Dropdown Flip Verification"
        subtitle="Open this select near the bottom of the viewport to verify upward flip positioning."
      >
        <div className="max-w-xs">
          <Select
            id="demo-select-bottom"
            label="Bottom Select (Flip Test)"
            value={bottomVal}
            onChange={setBottomVal}
            options={PROFILE_OPTIONS}
          />
        </div>
      </Card>

      <Dialog
        open={dialogOpen}
        onClose={() => setDialogOpen(false)}
        title="Accessible Modal Dialog"
        description="Focus is trapped inside this panel; Escape closes it and restores focus to the trigger button."
        footer={
          <>
            <Button variant="secondary" size="sm" onClick={() => setDialogOpen(false)}>
              Close
            </Button>
            <Button variant="primary" size="sm" onClick={() => setDialogOpen(false)}>
              Save Changes
            </Button>
          </>
        }
      >
        <p>
          Portal-rendered dialog with blurred scrim, keyboard focus trap, scroll lock,
          and natural enter motion respecting reduced-motion preferences.
        </p>
      </Dialog>

      <ConfirmDialog
        open={confirmOpen}
        onClose={() => setConfirmOpen(false)}
        onConfirm={() => {
          setConfirmOpen(false);
          toast({ title: "Action confirmed", variant: "warning" });
        }}
        title="Confirm Destructive Action"
        description="This confirms how destructive actions present a focused confirmation step without leaving the current context."
        confirmLabel="Confirm Action"
        tone="danger"
      />
    </div>
  );
}
