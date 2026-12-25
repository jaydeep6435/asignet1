import { Select } from "@/components/ui/Select";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Compass,
  Crosshair,
  Eye,
  EyeOff,
  GitBranch,
  Info,
  Layers,
  Maximize2,
  Network,
  Plus,
  RotateCcw,
  Search,
  Tag,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { EmptyState, ErrorState } from "@/components/ui/FeedbackStates";
import { Skeleton } from "@/components/ui/Skeleton";
import { trafficService } from "@/services/trafficService";
import {
  extractStructuredApiError,
  type StructuredApiError,
} from "@/services/apiClient";
import type {
  GraphDirectionFilter,
  GraphExploreEdge,
  GraphExploreNode,
  GraphExploreResponse,
  TrafficGraphResponse,
} from "@/types/traffic";
import { formatEpochSeconds } from "@/utils/formatters";

interface NetworkGraphExplorerProps {
  graphs: TrafficGraphResponse[];
  selectedGraphId: number | null;
  onSelectGraph: (graphId: number) => void;
}

interface SimNode extends GraphExploreNode {
  x: number;
  y: number;
  radius: number;
}

type LabelDisplayMode = "smart" | "all" | "selection";

interface ViewBudgetPreset {
  id: string;
  label: string;
  maxNodes: number;
  maxEdges: number;
}

const VIEW_BUDGET_PRESETS: readonly ViewBudgetPreset[] = [
  { id: "standard", label: "Standard (150 nodes / 350 edges)", maxNodes: 150, maxEdges: 350 },
  { id: "expanded", label: "Expanded (400 nodes / 1,000 edges)", maxNodes: 400, maxEdges: 1000 },
  { id: "dense", label: "Dense (1,000 nodes / 2,500 edges)", maxNodes: 1000, maxEdges: 2500 },
  { id: "max", label: "Full View (≤2,000 nodes / 5,000 edges)", maxNodes: 2000, maxEdges: 5000 },
];

const PROTOCOL_COLORS: Record<string, string> = {
  TCP: "#263C33",
  UDP: "#B49A69",
  ICMP: "#986D70",
};

function getProtocolColor(protocol: string): string {
  const key = protocol.trim().toUpperCase();
  return PROTOCOL_COLORS[key] ?? "#8E948C";
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes / 1024;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return `${value.toFixed(1)} ${units[idx]}`;
}

function buildTopologyLayout(
  nodes: GraphExploreNode[],
  edges: GraphExploreEdge[],
  focusNodeId: number | null,
  posCache: Map<number, { x: number; y: number }>
): SimNode[] {
  if (nodes.length === 0) return [];

  const n = nodes.length;
  const maxConn = Math.max(1, ...nodes.map((nd) => nd.total_connections));
  const sorted = [...nodes].sort(
    (a, b) => b.total_connections - a.total_connections || a.node_id - b.node_id
  );

  const neighbourMap = new Map<number, number[]>();
  for (const e of edges) {
    if (e.src_node_id === e.dst_node_id) continue;
    let aList = neighbourMap.get(e.src_node_id);
    if (!aList) {
      aList = [];
      neighbourMap.set(e.src_node_id, aList);
    }
    aList.push(e.dst_node_id);
    let bList = neighbourMap.get(e.dst_node_id);
    if (!bList) {
      bList = [];
      neighbourMap.set(e.dst_node_id, bList);
    }
    bList.push(e.src_node_id);
  }

  const simNodes: SimNode[] = sorted.map((nd, idx) => {
    const isFocus = focusNodeId !== null && nd.node_id === focusNodeId;
    const radius = isFocus
      ? 14
      : Math.max(
          5.5,
          Math.min(
            13,
            5.5 + (Math.log2(nd.total_connections + 1) / Math.log2(maxConn + 1)) * 7
          )
        );

    const cached = posCache.get(nd.node_id);
    if (cached && !isFocus) {
      return { ...nd, x: cached.x, y: cached.y, radius };
    }
    if (isFocus) {
      return { ...nd, x: 0, y: 0, radius };
    }

    const tier = idx < Math.min(10, Math.ceil(n * 0.12)) ? 1 : 2 + Math.floor(idx / 24);
    const angle = idx * 2.399963229728653;
    const baseDist =
      focusNodeId !== null
        ? 210 + Math.floor(idx / 14) * 95
        : tier === 1
          ? 110 + (idx % 4) * 32
          : 220 + tier * 68 + (idx % 7) * 18;
    return {
      ...nd,
      x: Math.cos(angle) * baseDist,
      y: Math.sin(angle) * baseDist,
      radius,
    };
  });

  const idxById = new Map<number, number>();
  simNodes.forEach((nd, i) => idxById.set(nd.node_id, i));

  const uncachedCount = simNodes.filter((nd) => !posCache.has(nd.node_id)).length;
  const iterations =
    uncachedCount === 0
      ? 12
      : n > 500
        ? 55
        : Math.min(125, Math.max(55, Math.round(900 / Math.sqrt(n))));

  const dxArr = new Float64Array(n);
  const dyArr = new Float64Array(n);
  const kRepel = n > 400 ? 6200 : 8800;
  const kSpring = 0.032;
  const idealLen = n > 400 ? 175 : 210;
  const cellSize = 280;

  for (let iter = 0; iter < iterations; iter++) {
    dxArr.fill(0);
    dyArr.fill(0);
    const cooling = 1 - iter / (iterations + 10);

    if (n <= 320) {
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          const vx = simNodes[i].x - simNodes[j].x;
          const vy = simNodes[i].y - simNodes[j].y;
          const distSq = vx * vx + vy * vy + 18;
          const force = kRepel / distSq;
          const dist = Math.sqrt(distSq);
          const fx = (vx / dist) * force;
          const fy = (vy / dist) * force;
          dxArr[i] += fx;
          dyArr[i] += fy;
          dxArr[j] -= fx;
          dyArr[j] -= fy;
        }
      }
    } else {
      const grid = new Map<string, number[]>();
      for (let i = 0; i < n; i++) {
        const cx = Math.floor(simNodes[i].x / cellSize);
        const cy = Math.floor(simNodes[i].y / cellSize);
        const key = `${cx},${cy}`;
        let bucket = grid.get(key);
        if (!bucket) {
          bucket = [];
          grid.set(key, bucket);
        }
        bucket.push(i);
      }
      for (let i = 0; i < n; i++) {
        const cx = Math.floor(simNodes[i].x / cellSize);
        const cy = Math.floor(simNodes[i].y / cellSize);
        for (let ox = -1; ox <= 1; ox++) {
          for (let oy = -1; oy <= 1; oy++) {
            const bucket = grid.get(`${cx + ox},${cy + oy}`);
            if (!bucket) continue;
            for (let b = 0; b < bucket.length; b++) {
              const j = bucket[b];
              if (j <= i) continue;
              const vx = simNodes[i].x - simNodes[j].x;
              const vy = simNodes[i].y - simNodes[j].y;
              const distSq = vx * vx + vy * vy + 24;
              const force = kRepel / distSq;
              const dist = Math.sqrt(distSq);
              const fx = (vx / dist) * force;
              const fy = (vy / dist) * force;
              dxArr[i] += fx;
              dyArr[i] += fy;
              dxArr[j] -= fx;
              dyArr[j] -= fy;
            }
          }
        }
      }
    }

    for (let eIdx = 0; eIdx < edges.length; eIdx++) {
      const e = edges[eIdx];
      const u = idxById.get(e.src_node_id);
      const v = idxById.get(e.dst_node_id);
      if (u === undefined || v === undefined || u === v) continue;
      const vx = simNodes[v].x - simNodes[u].x;
      const vy = simNodes[v].y - simNodes[u].y;
      const dist = Math.sqrt(vx * vx + vy * vy) || 1;
      const force = (dist - idealLen) * kSpring;
      const fx = (vx / dist) * force;
      const fy = (vy / dist) * force;
      dxArr[u] += fx;
      dyArr[u] += fy;
      dxArr[v] -= fx;
      dyArr[v] -= fy;
    }

    for (let i = 0; i < n; i++) {
      if (focusNodeId !== null && simNodes[i].node_id === focusNodeId) {
        simNodes[i].x = 0;
        simNodes[i].y = 0;
        continue;
      }
      dxArr[i] -= simNodes[i].x * 0.012;
      dyArr[i] -= simNodes[i].y * 0.012;
      const stepMag = Math.sqrt(dxArr[i] * dxArr[i] + dyArr[i] * dyArr[i]) || 1;
      const maxStep = (posCache.has(simNodes[i].node_id) ? 6 : 22) * cooling;
      const scale = Math.min(1, maxStep / stepMag);
      simNodes[i].x += dxArr[i] * scale;
      simNodes[i].y += dyArr[i] * scale;
    }
  }

  for (const nd of simNodes) {
    posCache.set(nd.node_id, { x: nd.x, y: nd.y });
  }
  return simNodes;
}

function distToQuadraticCurve(
  px: number,
  py: number,
  x0: number,
  y0: number,
  cx: number,
  cy: number,
  x1: number,
  y1: number
): number {
  let minD = Infinity;
  for (let t = 0.1; t <= 0.9; t += 0.1) {
    const mt = 1 - t;
    const bx = mt * mt * x0 + 2 * mt * t * cx + t * t * x1;
    const by = mt * mt * y0 + 2 * mt * t * cy + t * t * y1;
    const d = Math.hypot(px - bx, py - by);
    if (d < minD) minD = d;
  }
  return minD;
}

function drawPillLabel(
  ctx: CanvasRenderingContext2D,
  text: string,
  screenX: number,
  screenY: number,
  fontSize: number,
  highlighted: boolean
) {
  ctx.font = `${highlighted ? "600" : "500"} ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  const textW = ctx.measureText(text).width;
  const padX = 5;
  const boxW = textW + padX * 2;
  const boxH = fontSize + 5;
  const bx = screenX - boxW / 2;
  const by = screenY - boxH / 2;

  ctx.beginPath();
  ctx.roundRect(bx, by, boxW, boxH, 5);
  ctx.fillStyle = highlighted
    ? "rgba(48, 59, 50, 0.95)"
    : "rgba(255, 255, 255, 0.90)";
  ctx.fill();
  ctx.lineWidth = 1;
  ctx.strokeStyle = highlighted ? "#303B32" : "rgba(200, 203, 197, 0.95)";
  ctx.stroke();

  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = highlighted ? "#FFFFFF" : "#1E241E";
  ctx.fillText(text, screenX, screenY + 0.5);
}

export function NetworkGraphExplorer({
  graphs,
  selectedGraphId,
  onSelectGraph,
}: NetworkGraphExplorerProps) {
  const completedGraphs = useMemo(
    () => graphs.filter((g) => g.status === "completed"),
    [graphs]
  );

  const [protocolFilter, setProtocolFilter] = useState<string>("ALL");
  const [directionFilter, setDirectionFilter] =
    useState<GraphDirectionFilter>("all");
  const [searchInput, setSearchInput] = useState<string>("");
  const [appliedSearch, setAppliedSearch] = useState<string>("");
  const [focusNodeId, setFocusNodeId] = useState<number | null>(null);
  const [hops, setHops] = useState<1 | 2>(1);
  const [budgetId, setBudgetId] = useState<string>("standard");
  const [extraEdges, setExtraEdges] = useState<number>(0);
  const [labelMode, setLabelMode] = useState<LabelDisplayMode>("smart");
  const [visibleLabelStats, setVisibleLabelStats] = useState({
    shown: 0,
    total: 0,
  });

  const [data, setData] = useState<GraphExploreResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<StructuredApiError | null>(null);

  const [selectedNode, setSelectedNode] = useState<GraphExploreNode | null>(
    null
  );
  const [selectedEdge, setSelectedEdge] = useState<GraphExploreEdge | null>(
    null
  );
  const [hoveredNode, setHoveredNode] = useState<{
    node: SimNode;
    screenX: number;
    screenY: number;
  } | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const simNodesRef = useRef<SimNode[]>([]);
  const posCacheRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const viewRef = useRef({ tx: 0, ty: 0, scale: 1 });
  const dragRef = useRef<{
    mode: "pan" | "node" | null;
    nodeIndex: number;
    startX: number;
    startY: number;
    lastX: number;
    lastY: number;
    moved: boolean;
  }>({
    mode: null,
    nodeIndex: -1,
    startX: 0,
    startY: 0,
    lastX: 0,
    lastY: 0,
    moved: false,
  });

  const activePreset =
    VIEW_BUDGET_PRESETS.find((p) => p.id === budgetId) ??
    VIEW_BUDGET_PRESETS[0];
  const effectiveMaxNodes = Math.min(2000, activePreset.maxNodes);
  const effectiveMaxEdges = Math.min(5000, activePreset.maxEdges + extraEdges);

  const fetchExplore = useCallback(async () => {
    if (selectedGraphId === null) {
      setData(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await trafficService.exploreGraph(selectedGraphId, {
        max_nodes: effectiveMaxNodes,
        max_edges: effectiveMaxEdges,
        protocol: protocolFilter !== "ALL" ? protocolFilter : undefined,
        search: appliedSearch || undefined,
        focus_node_id: focusNodeId ?? undefined,
        hops: focusNodeId !== null ? hops : 1,
        direction: focusNodeId !== null ? directionFilter : "all",
      });
      setData(res);
      setSelectedEdge(null);
      if (focusNodeId !== null) {
        const focused =
          res.nodes.find((n) => n.node_id === focusNodeId) ?? null;
        if (focused) setSelectedNode(focused);
      } else if (appliedSearch) {
        const q = appliedSearch.toLowerCase();
        const matched =
          res.nodes.find(
            (n) =>
              n.ip.toLowerCase() === q || String(n.node_id) === appliedSearch
          ) ??
          res.nodes.find((n) => n.ip.toLowerCase().includes(q)) ??
          null;
        setSelectedNode(matched);
      } else {
        setSelectedNode(null);
      }
    } catch (err) {
      setError(extractStructuredApiError(err));
    } finally {
      setLoading(false);
    }
  }, [
    selectedGraphId,
    effectiveMaxNodes,
    effectiveMaxEdges,
    protocolFilter,
    appliedSearch,
    focusNodeId,
    hops,
    directionFilter,
  ]);

  useEffect(() => {
    void fetchExplore();
  }, [fetchExplore]);

  useEffect(() => {
    posCacheRef.current.clear();
    setProtocolFilter("ALL");
    setDirectionFilter("all");
    setSearchInput("");
    setAppliedSearch("");
    setFocusNodeId(null);
    setHops(1);
    setExtraEdges(0);
    setSelectedNode(null);
    setSelectedEdge(null);
  }, [selectedGraphId]);

  const parallelEdgeCurves = useMemo(() => {
    if (!data) return new Map<number, number>();
    const pairCounts = new Map<string, number>();
    const pairSeen = new Map<string, number>();
    for (const e of data.edges) {
      const a = Math.min(e.src_node_id, e.dst_node_id);
      const b = Math.max(e.src_node_id, e.dst_node_id);
      const key = `${a}:${b}`;
      pairCounts.set(key, (pairCounts.get(key) ?? 0) + 1);
    }
    const offsets = new Map<number, number>();
    for (const e of data.edges) {
      if (e.src_node_id === e.dst_node_id) {
        offsets.set(e.edge_id, 0);
        continue;
      }
      const a = Math.min(e.src_node_id, e.dst_node_id);
      const b = Math.max(e.src_node_id, e.dst_node_id);
      const key = `${a}:${b}`;
      const total = pairCounts.get(key) ?? 1;
      const idx = pairSeen.get(key) ?? 0;
      pairSeen.set(key, idx + 1);
      if (total === 1) {
        offsets.set(e.edge_id, 12);
      } else {
        const centered = idx - (total - 1) / 2;
        const sign = e.src_node_id < e.dst_node_id ? 1 : -1;
        offsets.set(e.edge_id, sign * centered * 18 + sign * 8);
      }
    }
    return offsets;
  }, [data]);

  const fitViewToNodes = useCallback(() => {
    const canvas = canvasRef.current;
    const nodes = simNodesRef.current;
    if (!canvas || nodes.length === 0) {
      viewRef.current = { tx: 0, ty: 0, scale: 1 };
      return;
    }
    const rect = canvas.getBoundingClientRect();
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const nd of nodes) {
      minX = Math.min(minX, nd.x - nd.radius);
      maxX = Math.max(maxX, nd.x + nd.radius);
      minY = Math.min(minY, nd.y - nd.radius);
      maxY = Math.max(maxY, nd.y + nd.radius);
    }
    const spanW = Math.max(100, maxX - minX);
    const spanH = Math.max(100, maxY - minY);
    const scale = Math.min(
      1.7,
      Math.max(
        0.22,
        Math.min((rect.width - 96) / spanW, (rect.height - 96) / spanH)
      )
    );
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    viewRef.current = {
      tx: rect.width / 2 - cx * scale,
      ty: rect.height / 2 - cy * scale,
      scale,
    };
  }, []);

  const centerOnNode = useCallback((nodeId: number) => {
    const canvas = canvasRef.current;
    const target = simNodesRef.current.find((n) => n.node_id === nodeId);
    if (!canvas || !target) return;
    const rect = canvas.getBoundingClientRect();
    const targetScale = Math.max(viewRef.current.scale, 1.15);
    viewRef.current = {
      tx: rect.width / 2 - target.x * targetScale,
      ty: rect.height / 2 - target.y * targetScale,
      scale: targetScale,
    };
  }, []);

  const drawCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !data) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const targetW = Math.max(1, Math.round(rect.width * dpr));
    const targetH = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, rect.width, rect.height);

    ctx.fillStyle = "rgba(137, 149, 140, 0.16)";
    const gridStep = 28;
    for (
      let gx = ((viewRef.current.tx % gridStep) + gridStep) % gridStep;
      gx < rect.width;
      gx += gridStep
    ) {
      for (
        let gy = ((viewRef.current.ty % gridStep) + gridStep) % gridStep;
        gy < rect.height;
        gy += gridStep
      ) {
        ctx.fillRect(gx, gy, 1.2, 1.2);
      }
    }

    const { tx, ty, scale } = viewRef.current;
    ctx.save();
    ctx.translate(tx, ty);
    ctx.scale(scale, scale);

    const nodes = simNodesRef.current;
    const nodeById = new Map<number, SimNode>();
    nodes.forEach((nd) => nodeById.set(nd.node_id, nd));

    const activeNodeId = selectedNode?.node_id ?? focusNodeId;

    for (const edge of data.edges) {
      const u = nodeById.get(edge.src_node_id);
      const v = nodeById.get(edge.dst_node_id);
      if (!u || !v) continue;

      const isSelectedEdge = selectedEdge?.edge_id === edge.edge_id;
      const isIncident =
        activeNodeId !== null &&
        (edge.src_node_id === activeNodeId ||
          edge.dst_node_id === activeNodeId);
      const dimmed = activeNodeId !== null && !isIncident && !isSelectedEdge;

      const baseColor = getProtocolColor(edge.protocol);
      ctx.strokeStyle = isSelectedEdge ? "#1E241E" : baseColor;
      ctx.globalAlpha = dimmed
        ? 0.12
        : isSelectedEdge
          ? 1
          : isIncident
            ? 0.92
            : 0.48;
      ctx.lineWidth = isSelectedEdge
        ? 2.8 / scale
        : isIncident
          ? 1.9 / scale
          : 1.1 / scale;

      if (u.node_id === v.node_id) {
        ctx.beginPath();
        ctx.arc(
          u.x + u.radius,
          u.y - u.radius,
          u.radius * 0.95,
          0,
          Math.PI * 2
        );
        ctx.stroke();
        continue;
      }

      const dx = v.x - u.x;
      const dy = v.y - u.y;
      const len = Math.hypot(dx, dy) || 1;
      const ux = dx / len;
      const uy = dy / len;
      const curve = parallelEdgeCurves.get(edge.edge_id) ?? 0;
      const cx = (u.x + v.x) / 2 - uy * curve;
      const cy = (u.y + v.y) / 2 + ux * curve;

      const endX = v.x - ux * (v.radius + 3);
      const endY = v.y - uy * (v.radius + 3);

      ctx.beginPath();
      ctx.moveTo(u.x + ux * u.radius, u.y + uy * u.radius);
      ctx.quadraticCurveTo(cx, cy, endX, endY);
      ctx.stroke();

      if (scale >= 0.45 || isIncident || isSelectedEdge) {
        const angle = Math.atan2(endY - cy, endX - cx);
        const arrowLen =
          (isSelectedEdge ? 9 : 6.5) / Math.max(0.65, Math.min(1.4, scale));
        ctx.fillStyle = isSelectedEdge ? "#1E241E" : baseColor;
        ctx.beginPath();
        ctx.moveTo(endX, endY);
        ctx.lineTo(
          endX - arrowLen * Math.cos(angle - Math.PI / 6),
          endY - arrowLen * Math.sin(angle - Math.PI / 6)
        );
        ctx.lineTo(
          endX - arrowLen * Math.cos(angle + Math.PI / 6),
          endY - arrowLen * Math.sin(angle + Math.PI / 6)
        );
        ctx.closePath();
        ctx.fill();
      }
    }

    ctx.globalAlpha = 1;

    for (const nd of nodes) {
      const isSelected = selectedNode?.node_id === nd.node_id;
      const isFocus = focusNodeId === nd.node_id;
      const isHovered = hoveredNode?.node.node_id === nd.node_id;
      const isNeighbour =
        activeNodeId !== null &&
        data.edges.some(
          (e) =>
            (e.src_node_id === activeNodeId && e.dst_node_id === nd.node_id) ||
            (e.dst_node_id === activeNodeId && e.src_node_id === nd.node_id)
        );
      const dimmed =
        activeNodeId !== null && nd.node_id !== activeNodeId && !isNeighbour;

      ctx.globalAlpha = dimmed ? 0.28 : 1;

      if (isSelected || isFocus || isHovered) {
        ctx.beginPath();
        ctx.arc(nd.x, nd.y, nd.radius + 5, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(83, 100, 90, 0.24)";
        ctx.fill();
      }

      ctx.beginPath();
      ctx.arc(nd.x, nd.y, nd.radius, 0, Math.PI * 2);
      ctx.fillStyle =
        isSelected || isFocus
          ? "#303B32"
          : nd.total_connections >= 20
            ? "#53645A"
            : "#F4F3EE";
      ctx.fill();
      ctx.lineWidth =
        (isSelected || isFocus ? 2.2 : 1.4) / Math.max(0.7, scale);
      ctx.strokeStyle = isSelected || isFocus ? "#FFFFFF" : "#456451";
      ctx.stroke();
    }

    ctx.restore();

    const fontSize = Math.round(
      Math.max(9.5, Math.min(12.5, 9.5 + scale * 1.4))
    );
    const placedBoxes: { x0: number; y0: number; x1: number; y1: number }[] = [];
    let shownCount = 0;

    const labelOrder = [...nodes].sort((a, b) => {
      const aPri =
        a.node_id === selectedNode?.node_id ||
        a.node_id === focusNodeId ||
        a.node_id === hoveredNode?.node.node_id
          ? 1
          : 0;
      const bPri =
        b.node_id === selectedNode?.node_id ||
        b.node_id === focusNodeId ||
        b.node_id === hoveredNode?.node.node_id
          ? 1
          : 0;
      if (aPri !== bPri) return bPri - aPri;
      return b.total_connections - a.total_connections;
    });

    for (let i = 0; i < labelOrder.length; i++) {
      const nd = labelOrder[i];
      const isActive =
        nd.node_id === selectedNode?.node_id ||
        nd.node_id === focusNodeId ||
        nd.node_id === hoveredNode?.node.node_id;

      if (labelMode === "selection" && !isActive) continue;

      const sx = nd.x * scale + tx;
      const sy = nd.y * scale + ty + nd.radius * scale + 11;

      if (sx < -60 || sx > rect.width + 60 || sy < -20 || sy > rect.height + 20) {
        continue;
      }

      if (labelMode === "smart" && !isActive) {
        const approxW = nd.ip.length * (fontSize * 0.62) + 12;
        const approxH = fontSize + 7;
        const box = {
          x0: sx - approxW / 2,
          y0: sy - approxH / 2,
          x1: sx + approxW / 2,
          y1: sy + approxH / 2,
        };
        const collides = placedBoxes.some(
          (b) =>
            !(
              box.x1 < b.x0 ||
              box.x0 > b.x1 ||
              box.y1 < b.y0 ||
              box.y0 > b.y1
            )
        );
        if (collides) continue;
        placedBoxes.push(box);
      }

      drawPillLabel(ctx, nd.ip, sx, sy, fontSize, isActive);
      shownCount += 1;
    }

    setVisibleLabelStats((prev) =>
      prev.shown === shownCount && prev.total === nodes.length
        ? prev
        : { shown: shownCount, total: nodes.length }
    );

    ctx.restore();
  }, [
    data,
    focusNodeId,
    hoveredNode,
    labelMode,
    parallelEdgeCurves,
    selectedEdge,
    selectedNode,
  ]);

  useEffect(() => {
    if (!data) {
      simNodesRef.current = [];
      return;
    }
    simNodesRef.current = buildTopologyLayout(
      data.nodes,
      data.edges,
      focusNodeId,
      posCacheRef.current
    );
    if (appliedSearch && selectedNode) {
      centerOnNode(selectedNode.node_id);
    } else {
      fitViewToNodes();
    }
    drawCanvas();
  }, [
    data,
    focusNodeId,
    appliedSearch,
    selectedNode,
    centerOnNode,
    fitViewToNodes,
    drawCanvas,
  ]);

  useEffect(() => {
    drawCanvas();
  }, [drawCanvas]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const obs = new ResizeObserver(() => {
      fitViewToNodes();
      drawCanvas();
    });
    obs.observe(el);
    return () => obs.disconnect();
  }, [fitViewToNodes, drawCanvas]);

  const screenToWorld = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0, sx: 0, sy: 0 };
    const rect = canvas.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    return {
      sx,
      sy,
      x: (sx - viewRef.current.tx) / viewRef.current.scale,
      y: (sy - viewRef.current.ty) / viewRef.current.scale,
    };
  };

  const findNodeAt = (wx: number, wy: number): number => {
    const nodes = simNodesRef.current;
    for (let i = nodes.length - 1; i >= 0; i--) {
      const nd = nodes[i];
      if (Math.hypot(wx - nd.x, wy - nd.y) <= nd.radius + 6) {
        return i;
      }
    }
    return -1;
  };

  const findEdgeAt = (wx: number, wy: number): GraphExploreEdge | null => {
    if (!data) return null;
    const nodeById = new Map<number, SimNode>();
    simNodesRef.current.forEach((nd) => nodeById.set(nd.node_id, nd));
    let best: GraphExploreEdge | null = null;
    let bestDist = 9 / Math.max(0.5, viewRef.current.scale);

    for (const e of data.edges) {
      const u = nodeById.get(e.src_node_id);
      const v = nodeById.get(e.dst_node_id);
      if (!u || !v || u.node_id === v.node_id) continue;
      const dx = v.x - u.x;
      const dy = v.y - u.y;
      const len = Math.hypot(dx, dy) || 1;
      const curve = parallelEdgeCurves.get(e.edge_id) ?? 0;
      const cx = (u.x + v.x) / 2 - (dy / len) * curve;
      const cy = (u.y + v.y) / 2 + (dx / len) * curve;
      const d = distToQuadraticCurve(wx, wy, u.x, u.y, cx, cy, v.x, v.y);
      if (d < bestDist) {
        bestDist = d;
        best = e;
      }
    }
    return best;
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const { x, y } = screenToWorld(e.clientX, e.clientY);
    const hitIdx = findNodeAt(x, y);
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      mode: hitIdx >= 0 ? "node" : "pan",
      nodeIndex: hitIdx,
      startX: e.clientX,
      startY: e.clientY,
      lastX: e.clientX,
      lastY: e.clientY,
      moved: false,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = dragRef.current;
    if (d.mode !== null) {
      const dxScreen = e.clientX - d.lastX;
      const dyScreen = e.clientY - d.lastY;
      if (Math.hypot(e.clientX - d.startX, e.clientY - d.startY) > 3) {
        d.moved = true;
      }
      d.lastX = e.clientX;
      d.lastY = e.clientY;
      if (d.mode === "pan") {
        viewRef.current.tx += dxScreen;
        viewRef.current.ty += dyScreen;
      } else if (d.mode === "node" && d.nodeIndex >= 0) {
        const nd = simNodesRef.current[d.nodeIndex];
        if (nd) {
          nd.x += dxScreen / viewRef.current.scale;
          nd.y += dyScreen / viewRef.current.scale;
          posCacheRef.current.set(nd.node_id, { x: nd.x, y: nd.y });
        }
      }
      drawCanvas();
      return;
    }

    const { x, y, sx, sy } = screenToWorld(e.clientX, e.clientY);
    const hitIdx = findNodeAt(x, y);
    if (hitIdx >= 0) {
      setHoveredNode({
        node: simNodesRef.current[hitIdx],
        screenX: sx,
        screenY: sy,
      });
    } else {
      setHoveredNode(null);
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = dragRef.current;
    if (!d.moved) {
      const { x, y } = screenToWorld(e.clientX, e.clientY);
      const hitIdx = findNodeAt(x, y);
      if (hitIdx >= 0) {
        setSelectedNode(simNodesRef.current[hitIdx]);
        setSelectedEdge(null);
      } else {
        const hitEdge = findEdgeAt(x, y);
        if (hitEdge) {
          setSelectedEdge(hitEdge);
          setSelectedNode(null);
        } else {
          setSelectedNode(null);
          setSelectedEdge(null);
        }
      }
    }
    dragRef.current.mode = null;
    dragRef.current.nodeIndex = -1;
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const { sx, sy } = screenToWorld(e.clientX, e.clientY);
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    const nextScale = Math.min(
      3.5,
      Math.max(0.18, viewRef.current.scale * factor)
    );
    const ratio = nextScale / viewRef.current.scale;
    viewRef.current.tx = sx - (sx - viewRef.current.tx) * ratio;
    viewRef.current.ty = sy - (sy - viewRef.current.ty) * ratio;
    viewRef.current.scale = nextScale;
    drawCanvas();
  };

  const zoomBy = (factor: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const cx = rect.width / 2;
    const cy = rect.height / 2;
    const nextScale = Math.min(
      3.5,
      Math.max(0.18, viewRef.current.scale * factor)
    );
    const ratio = nextScale / viewRef.current.scale;
    viewRef.current.tx = cx - (cx - viewRef.current.tx) * ratio;
    viewRef.current.ty = cy - (cy - viewRef.current.ty) * ratio;
    viewRef.current.scale = nextScale;
    drawCanvas();
  };

  const handleResetFilters = () => {
    setProtocolFilter("ALL");
    setDirectionFilter("all");
    setSearchInput("");
    setAppliedSearch("");
    setFocusNodeId(null);
    setHops(1);
    setExtraEdges(0);
    setSelectedNode(null);
    setSelectedEdge(null);
  };

  const handleResetLayout = () => {
    posCacheRef.current.clear();
    if (data) {
      simNodesRef.current = buildTopologyLayout(
        data.nodes,
        data.edges,
        focusNodeId,
        posCacheRef.current
      );
      fitViewToNodes();
      drawCanvas();
    }
  };

  if (completedGraphs.length === 0) {
    return null;
  }

  const protocolOptions = [
    "ALL",
    ...(data?.stats.protocol_distribution.map((p) => p.protocol) ?? []),
  ].filter((v, idx, arr) => arr.indexOf(v) === idx);

  const canLoadMore =
    data !== null &&
    data.rendered_edge_count < data.filtered_edge_count &&
    effectiveMaxEdges < 5000;

  return (
    <section className="rounded-2xl border border-[#D9D5CB] bg-white p-6 shadow-ambient">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-[#EFF2EE] text-[#456451]">
              <Network className="h-4 w-4" />
            </span>
            <h2 className="text-[18px] font-semibold tracking-tight text-[#1E241E]">
              Network explorer
            </h2>
            {data && (
              <span className="rounded-full border border-[#C8CBC5] bg-[#F4F3EE] px-2.5 py-0.5 font-mono text-[11px] font-medium text-[#303B32]">
                {data.window_strategy.replace(/_/g," ")}
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-[#6E7A70]">
            Select a host or flow to inspect it. Expand a host to explore its neighbours.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {completedGraphs.length > 1 && completedGraphs.map((g) => {
            const active = g.id === selectedGraphId;
            return (
              <button
                key={g.id}
                type="button"
                onClick={() => onSelectGraph(g.id)}
                className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 font-mono text-[11px] font-medium transition-colors ${
                  active
                    ? "border-[#303B32] bg-[#303B32] text-white"
                    : "border-[#D9D5CB] bg-[#F6F5F0] text-[#53645A] hover:border-[#89958C] hover:text-[#1E241E]"
                }`}
              >
                <span>
                  Graph #{g.graph_number} · {g.edge_count.toLocaleString()} edges
                </span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="mt-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#EAE8E0] bg-[#FAF9F5] p-3">
        <div className="flex flex-wrap items-center gap-2">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              setAppliedSearch(searchInput.trim());
            }}
            className="flex items-center gap-1.5"
          >
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#89958C]" />
              <input
                type="text"
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
                placeholder="Search & locate IP or ID..."
                className="h-8 w-48 rounded-lg border border-[#D9D5CB] bg-white pl-8 pr-2.5 font-mono text-xs text-[#1E241E] placeholder:text-[#89958C] focus:border-[#53645A] focus:outline-none"
              />
            </div>
            <button
              type="submit"
              className="h-8 rounded-lg border border-[#D9D5CB] bg-white px-2.5 text-xs font-medium text-[#303B32] hover:border-[#89958C]"
            >
              Locate
            </button>
          </form>

          <Select
            ariaLabel="Filter by protocol"
            value={protocolFilter}
            onChange={(value) => setProtocolFilter(value)}
            className="!w-auto min-w-[9rem] max-w-full" size="sm"
            options={protocolOptions.map(value => ({ value, label: value === "ALL" ? "All Protocols" : value }))}
          />

          {focusNodeId !== null && (
            <button
              type="button"
              onClick={() => {
                setFocusNodeId(null);
                setHops(1);
                setDirectionFilter("all");
              }}
              className="inline-flex h-8 items-center gap-1 rounded-lg border border-[#B8C7BC] bg-[#EBF1EC] px-2.5 text-xs font-medium text-[#2F4A39]"
            >
              <Crosshair className="h-3.5 w-3.5" />
              Node #{focusNodeId} ({hops}-hop) ×
            </button>
          )}

          {(protocolFilter !== "ALL" ||
            appliedSearch !== "" ||
            focusNodeId !== null ||
            extraEdges > 0) && (
            <button
              type="button"
              onClick={handleResetFilters}
              className="aegis-btn-base aegis-btn-pearl inline-flex h-8 items-center gap-1 rounded-[14px] px-2.5 text-xs font-medium"
            >
              <RotateCcw className="h-3 w-3" />
              Reset Filters
            </button>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {canLoadMore && (
            <button
              type="button"
              onClick={() => setExtraEdges((prev) => prev + 500)}
              className="aegis-btn-base aegis-btn-subtle inline-flex h-8 items-center gap-1 rounded-[14px] px-2.5 text-xs font-medium"
            >
              <Plus className="h-3.5 w-3.5" />
              Load More Edges
            </button>
          )}
          <button
            type="button"
            onClick={() => zoomBy(1.22)}
            aria-label="Zoom in"
            className="aegis-btn-base aegis-btn-pearl inline-flex h-8 w-8 items-center justify-center rounded-[14px]"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => zoomBy(0.82)}
            aria-label="Zoom out"
            className="aegis-btn-base aegis-btn-pearl inline-flex h-8 w-8 items-center justify-center rounded-[14px]"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              fitViewToNodes();
              drawCanvas();
            }}
            aria-label="Fit graph to screen"
            className="aegis-btn-base aegis-btn-pearl inline-flex h-8 items-center gap-1 rounded-[14px] px-2.5 text-xs font-medium"
          >
            <Maximize2 className="h-3 w-3" />
            Fit
          </button>
          <button
            type="button"
            onClick={handleResetLayout}
            className="aegis-btn-base aegis-btn-pearl inline-flex h-8 items-center gap-1 rounded-[14px] px-2.5 text-xs font-medium"
          >
            <Layers className="h-3 w-3" />
            Reset Layout
          </button>
        </div>
        <details className="fold mt-3">
          <summary>Labels, density and direction</summary>
          <div className="flex flex-wrap items-center gap-3">
          <div
            className="aegis-glass-inset inline-flex flex-wrap items-center gap-1 rounded-[16px] p-1"
            role="group"
            aria-label="IP label display mode"
          >
            <button
              type="button"
              onClick={() => setLabelMode("smart")}
              className={`aegis-btn-base inline-flex h-7 items-center gap-1.5 rounded-[12px] px-2.5 text-[11px] font-medium ${
                labelMode === "smart"
                  ? "aegis-btn-primary"
                  : "aegis-btn-pearl"
              }`}
              title="Collision-aware IP labels (prioritizes hubs & selected hosts)"
            >
              <Tag className="h-3 w-3" />
              Smart Labels
            </button>
            <button
              type="button"
              onClick={() => setLabelMode("all")}
              className={`aegis-btn-base inline-flex h-7 items-center gap-1.5 rounded-[12px] px-2.5 text-[11px] font-medium ${
                labelMode === "all"
                  ? "aegis-btn-primary"
                  : "aegis-btn-pearl"
              }`}
              title="Show IP labels for all currently rendered nodes"
            >
              <Eye className="h-3 w-3" />
              Show All IPs
            </button>
            <button
              type="button"
              onClick={() => setLabelMode("selection")}
              className={`aegis-btn-base inline-flex h-7 items-center gap-1.5 rounded-[12px] px-2.5 text-[11px] font-medium ${
                labelMode === "selection"
                  ? "aegis-btn-primary"
                  : "aegis-btn-pearl"
              }`}
              title="Hide non-active labels (keeps hover & selected visible)"
            >
              <EyeOff className="h-3 w-3" />
              Hide
            </button>
          </div>

          <Select
            ariaLabel="Graph view density"
            value={budgetId}
            onChange={(value) => {
              setBudgetId(value);
              setExtraEdges(0);
            }}
            className="!w-auto min-w-[9rem] max-w-full" size="sm"
            options={VIEW_BUDGET_PRESETS.map(p => ({ value: p.id, label: p.label }))}
          />
          <Select
            ariaLabel="Filter by direction"
            value={directionFilter}
            disabled={focusNodeId === null}
            onChange={(value) =>
              setDirectionFilter(value as GraphDirectionFilter)
            }
            className="!w-auto min-w-[9rem] max-w-full" size="sm"
            options={[
              { value: "all", label: "All Directions" },
              { value: "outbound", label: "Outbound Only" },
              { value: "inbound", label: "Inbound Only" }
            ]}
          />
          </div>
        </details>
      </div>

      {data && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#EAE8E0] bg-[#F4F3EE]/85 px-3.5 py-2 text-[11px] text-[#53645A]">
          <div className="flex flex-wrap items-center gap-3 font-mono">
            <span>
              <strong className="text-[#1E241E]">Stored Graph:</strong>{" "}
              {data.stats.total_nodes.toLocaleString()} nodes ·{" "}
              {data.stats.total_edges.toLocaleString()} edges
            </span>
            <span>|</span>
            <span>
              <strong className="text-[#1E241E]">Rendered View:</strong>{" "}
              {data.rendered_node_count.toLocaleString()} nodes ·{" "}
              {data.rendered_edge_count.toLocaleString()} edges
            </span>
            <span>|</span>
            <span>
              <strong className="text-[#1E241E]">IP Labels:</strong>{" "}
              {visibleLabelStats.shown}/{visibleLabelStats.total} (
              {labelMode === "all"
                ? "All Rendered"
                : labelMode === "smart"
                  ? "Collision-Aware"
                  : "Selection/Hover"}
              )
            </span>
          </div>
          <span className="rounded-full border border-[#C8CBC5] bg-white px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-[#303B32]">
            {data.sampled
              ? `Sampled (${data.sampling_strategy.replace(/_/g, " ")})`
              : "Complete Graph"}
          </span>
        </div>
      )}

      {error && !data ? (
        <div className="mt-4">
          <ErrorState
            title={error.errorCode ?? "GRAPH_EXPLORE_FAILED"}
            statusCode={error.statusCode}
            message={error.message}
            onRetry={() => void fetchExplore()}
          />
        </div>
      ) : loading && !data ? (
        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-12">
          <Skeleton className="h-[540px] rounded-2xl lg:col-span-8" />
          <Skeleton className="h-[540px] rounded-2xl lg:col-span-4" />
        </div>
      ) : data && data.nodes.length === 0 ? (
        <div className="mt-4">
          <EmptyState
            icon={<Network className="h-5 w-5" />}
            title="No matching nodes or flows"
            description="Adjust the IP search, protocol filter, or direction filter to view topology."
          />
        </div>
      ) : data ? (
        <div className="mt-4 grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div
            ref={containerRef}
            className="relative h-[540px] overflow-hidden rounded-2xl border border-[#D9D5CB] bg-[#FAF9F5] lg:col-span-8"
          >
            <canvas
              ref={canvasRef}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerLeave={() => {
                dragRef.current.mode = null;
                setHoveredNode(null);
              }}
              onWheel={handleWheel}
              className="h-full w-full cursor-grab active:cursor-grabbing"
            />

            <div className="pointer-events-none absolute left-3 top-3 flex flex-wrap items-center gap-2 rounded-full border border-[#D9D5CB] bg-white/90 px-3 py-1 text-[10px] font-medium text-[#303B32] shadow-2xs backdrop-blur-sm">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[#456451]" /> TCP
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[#9C8259]" /> UDP
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[#B58C87]" /> ICMP
              </span>
              <span className="text-[#89958C]">· Drag nodes · Scroll zoom</span>
            </div>

            {loading && (
              <div className="absolute right-3 top-3 rounded-full border border-[#C8CBC5] bg-white/90 px-3 py-1 font-mono text-[11px] text-[#303B32] shadow-xs backdrop-blur-sm">
                Loading topology...
              </div>
            )}

            {hoveredNode && (
              <div
                style={{
                  left: Math.min(hoveredNode.screenX + 12, 520),
                  top: Math.max(10, hoveredNode.screenY - 10),
                }}
                className="pointer-events-none absolute z-20 rounded-xl border border-[#D9D5CB] bg-white/95 px-3 py-2 text-[11px] shadow-md backdrop-blur-sm"
              >
                <p className="font-mono font-semibold text-[#1E241E]">
                  {hoveredNode.node.ip}
                </p>
                <p className="font-mono text-[#53645A]">
                  Node #{hoveredNode.node.node_id} · Out{" "}
                  {hoveredNode.node.out_flow_count.toLocaleString()} · In{" "}
                  {hoveredNode.node.in_flow_count.toLocaleString()}
                </p>
              </div>
            )}
          </div>

          <div className="flex flex-col gap-4 lg:col-span-4">
            <div className="rounded-2xl border border-[#D9D5CB] bg-[#FCFBF8] p-4">
              {selectedNode ? (
                <div className="space-y-3">
                  <div>
                    <span className="text-[10px] font-semibold uppercase tracking-[0.08em] text-[#6E7A70]">
                      Selected Host Node
                    </span>
                    <h3 className="mt-0.5 font-mono text-sm font-semibold text-[#1E241E]">
                      {selectedNode.ip}
                    </h3>
                    <p className="font-mono text-[11px] text-[#53645A]">
                      Node ID #{selectedNode.node_id}
                    </p>
                  </div>

                  <div className="flex flex-wrap gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        setFocusNodeId(selectedNode.node_id);
                        setHops(1);
                      }}
                      className="inline-flex items-center gap-1 rounded-full bg-[#303B32] px-3 py-1 text-[11px] font-medium text-white hover:bg-[#232C25]"
                    >
                      <Compass className="h-3 w-3" />
                      Expand 1-Hop
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setFocusNodeId(selectedNode.node_id);
                        setHops(2);
                      }}
                      className="inline-flex items-center gap-1 rounded-full border border-[#C8CBC5] bg-[#EFF2EE] px-3 py-1 text-[11px] font-medium text-[#303B32] hover:border-[#89958C]"
                    >
                      <GitBranch className="h-3 w-3" />
                      Expand 2-Hop
                    </button>
                  </div>

                  <div className="grid grid-cols-3 gap-2 font-mono text-xs">
                    <div className="rounded-lg border border-[#EAE8E0] bg-white p-2">
                      <span className="block text-[10px] text-[#6E7A70]">
                        Out-Deg
                      </span>
                      <span className="font-semibold text-[#1E241E]">
                        {selectedNode.out_flow_count.toLocaleString()}
                      </span>
                    </div>
                    <div className="rounded-lg border border-[#EAE8E0] bg-white p-2">
                      <span className="block text-[10px] text-[#6E7A70]">
                        In-Deg
                      </span>
                      <span className="font-semibold text-[#1E241E]">
                        {selectedNode.in_flow_count.toLocaleString()}
                      </span>
                    </div>
                    <div className="rounded-lg border border-[#EAE8E0] bg-white p-2">
                      <span className="block text-[10px] text-[#6E7A70]">
                        Total
                      </span>
                      <span className="font-semibold text-[#1E241E]">
                        {selectedNode.total_connections.toLocaleString()}
                      </span>
                    </div>
                  </div>

                  <div className="space-y-1.5 rounded-xl border border-[#EAE8E0] bg-white p-3 font-mono text-[11px] text-[#53645A]">
                    <div className="flex justify-between">
                      <span>Out Bytes / Pkts</span>
                      <span className="font-semibold text-[#1E241E]">
                        {formatBytes(selectedNode.out_bytes_total)} /{" "}
                        {selectedNode.out_packets_total.toLocaleString()}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span>In Bytes / Pkts</span>
                      <span className="font-semibold text-[#1E241E]">
                        {formatBytes(selectedNode.in_bytes_total)} /{" "}
                        {selectedNode.in_packets_total.toLocaleString()}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span>Unique Dst / Src Ports</span>
                      <span className="font-semibold text-[#1E241E]">
                        {selectedNode.unique_dst_ports} /{" "}
                        {selectedNode.unique_src_ports}
                      </span>
                    </div>
                  </div>
                </div>
              ) : selectedEdge ? (
                <div className="space-y-3">
                  <div>
                    <span className="text-[10px] font-semibold uppercase tracking-[0.08em] text-[#6E7A70]">
                      Selected Directed Flow
                    </span>
                    <h3 className="mt-0.5 font-mono text-xs font-semibold text-[#1E241E]">
                      Flow #{selectedEdge.flow_id} · Edge #{selectedEdge.edge_id}
                    </h3>
                    <p className="mt-1 font-mono text-[11px] text-[#303B32]">
                      {selectedEdge.src_ip}:{selectedEdge.src_port ?? "—"} →{" "}
                      {selectedEdge.dst_ip}:{selectedEdge.dst_port ?? "—"}
                    </p>
                  </div>

                  <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                    <div className="rounded-lg border border-[#EAE8E0] bg-white p-2">
                      <span className="block text-[10px] text-[#6E7A70]">
                        Protocol / Dir
                      </span>
                      <span className="font-semibold text-[#1E241E]">
                        {selectedEdge.protocol || "—"} · Outbound
                      </span>
                    </div>
                    <div className="rounded-lg border border-[#EAE8E0] bg-white p-2">
                      <span className="block text-[10px] text-[#6E7A70]">
                        Duration
                      </span>
                      <span className="font-semibold text-[#1E241E]">
                        {selectedEdge.flow_duration_sec != null
                          ? `${selectedEdge.flow_duration_sec.toFixed(3)}s`
                          : "—"}
                      </span>
                    </div>
                  </div>

                  <div className="space-y-1.5 rounded-xl border border-[#EAE8E0] bg-white p-3 font-mono text-[11px] text-[#53645A]">
                    <div className="flex justify-between">
                      <span>Packets (Fwd / Bwd)</span>
                      <span className="font-semibold text-[#1E241E]">
                        {selectedEdge.total_packets.toLocaleString()} (
                        {selectedEdge.fwd_packets ?? 0} /{" "}
                        {selectedEdge.bwd_packets ?? 0})
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span>Bytes (Fwd / Bwd)</span>
                      <span className="font-semibold text-[#1E241E]">
                        {formatBytes(selectedEdge.total_bytes)} (
                        {selectedEdge.fwd_bytes ?? 0} /{" "}
                        {selectedEdge.bwd_bytes ?? 0})
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span>TCP Flags (S/A/F/R)</span>
                      <span className="font-semibold text-[#1E241E]">
                        {selectedEdge.syn_count ?? 0}/
                        {selectedEdge.ack_count ?? 0}/
                        {selectedEdge.fin_count ?? 0}/
                        {selectedEdge.rst_count ?? 0}
                      </span>
                    </div>
                    {selectedEdge.flow_start_ts != null && (
                      <div className="flex justify-between">
                        <span>Start Time</span>
                        <span className="font-semibold text-[#1E241E]">
                          {formatEpochSeconds(selectedEdge.flow_start_ts)}
                        </span>
                      </div>
                    )}
                  </div>

                  <p className="flex items-center gap-1.5 text-[10px] text-[#89958C]">
                    <Info className="h-3 w-3 shrink-0" />
                    Ground-truth labels are isolated from graph artifacts.
                  </p>
                </div>
              ) : (
                <div className="py-3 text-center">
                  <Activity className="mx-auto h-5 w-5 text-[#89958C]" />
                  <p className="mt-1.5 text-xs font-medium text-[#1E241E]">
                    Select a node or edge
                  </p>
                  <p className="mt-0.5 text-[11px] text-[#6E7A70]">
                    Click any host or flow arrow to inspect stored Parquet
                    metadata and expand 1-hop or 2-hop neighbourhoods.
                  </p>
                </div>
              )}
            </div>

            <details className="fold"><summary><GitBranch size={16} />Graph statistics and hubs</summary>
              <div className="mt-3 grid grid-cols-2 gap-2.5 text-xs">
                <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3">
                  <span className="block text-[10px] font-semibold uppercase tracking-[0.05em] text-[#557568]">
                    Components
                  </span>
                  <span className="mt-0.5 block font-mono text-sm font-semibold tabular-nums text-[#263C33]">
                    {data.stats.connected_components.toLocaleString()}
                  </span>
                </div>
                <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3">
                  <span className="block text-[10px] font-semibold uppercase tracking-[0.05em] text-[#557568]">
                    Isolated Nodes
                  </span>
                  <span className="mt-0.5 block font-mono text-sm font-semibold tabular-nums text-[#263C33]">
                    {data.stats.isolated_nodes.toLocaleString()}
                  </span>
                </div>
                <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3">
                  <span className="block text-[10px] font-semibold uppercase tracking-[0.05em] text-[#557568]">
                    Avg In / Out Deg
                  </span>
                  <span className="mt-0.5 block font-mono text-sm font-semibold tabular-nums text-[#263C33]">
                    {data.stats.degree_summary.avg_in_degree} /{" "}
                    {data.stats.degree_summary.avg_out_degree}
                  </span>
                </div>
                <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3">
                  <span className="block text-[10px] font-semibold uppercase tracking-[0.05em] text-[#557568]">
                    Max In / Out Deg
                  </span>
                  <span className="mt-0.5 block font-mono text-sm font-semibold tabular-nums text-[#263C33]">
                    {data.stats.degree_summary.max_in_degree.toLocaleString()} /{" "}
                    {data.stats.degree_summary.max_out_degree.toLocaleString()}
                  </span>
                </div>
              </div>

              <div className="mt-4 space-y-2">
                <span className="text-[10px] font-semibold uppercase tracking-[0.08em] text-[#557568]">
                  Protocol Distribution
                </span>
                {data.stats.protocol_distribution.slice(0, 4).map((p) => (
                  <div key={p.protocol} className="space-y-1 text-[11px]">
                    <div className="flex justify-between font-mono">
                      <span className="font-medium text-[#263C33]">{p.protocol}</span>
                      <span className="tabular-nums text-[#557568]">
                        {p.count.toLocaleString()} ({p.pct.toFixed(1)}%)
                      </span>
                    </div>
                    <div className="aegis-glass-inset h-2 w-full overflow-hidden rounded-full">
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{
                          width: `${Math.min(100, p.pct)}%`,
                          backgroundColor: getProtocolColor(p.protocol),
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              <div className="mt-4 space-y-2">
                <span className="text-[10px] font-semibold uppercase tracking-[0.08em] text-[#557568]">
                  High-Connectivity Hubs
                </span>
                <div className="max-h-40 space-y-1.5 overflow-y-auto pr-1">
                  {data.stats.top_hubs.slice(0, 5).map((hub) => (
                    <button
                      key={hub.node_id}
                      type="button"
                      onClick={() => {
                        setFocusNodeId(hub.node_id);
                        setHops(1);
                        setSelectedNode(hub);
                        setSelectedEdge(null);
                      }}
                      className="aegis-glass-card aegis-glass-pearl flex w-full items-center justify-between gap-2 rounded-xl px-3 py-2 text-left font-mono text-[11px]"
                    >
                      <span className="truncate font-semibold text-[#263C33]">
                        {hub.ip}
                      </span>
                      <span className="shrink-0 tabular-nums text-[#557568]">
                        {hub.total_connections.toLocaleString()} flows
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            </details>
          </div>
        </div>
      ) : null}
    </section>
  );
}
