import {
  AmbientLight,
  BufferGeometry,
  Color,
  DirectionalLight,
  DoubleSide,
  Float32BufferAttribute,
  Group,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshLambertMaterial,
  OrthographicCamera,
  Points,
  PointsMaterial,
  Raycaster,
  Scene,
  Spherical,
  Vector2,
  Vector3,
  WebGLRenderer,
} from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

type ProvinceMesh = { vertices: number[]; faces: number[]; outline: number[] };
type Relief = { coordinateScale: number; provinces: Record<string, ProvinceMesh> };
type Gauge = {
  station: string;
  longitude: number;
  latitude: number;
  province: string;
  rain_mm: number;
  color: string;
};
type Data = {
  selected: string;
  climate: boolean;
  noun: string;
  counts: Record<string, number>;
  colors: Record<string, string>;
  stations: Gauge[];
};
const ORIGIN_LON = 84.1, ORIGIN_LAT = 28.4;
const KM_PER_DEG = 111.2, KM_PER_LON = KM_PER_DEG * Math.cos(ORIGIN_LAT * Math.PI / 180);
const RELIEF = 5;
const east = (lon: number) => (lon - ORIGIN_LON) * KM_PER_LON;
const south = (lat: number) => (ORIGIN_LAT - lat) * KM_PER_DEG;
const fmt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });

async function loadMesh(): Promise<Relief> {
  const response = await fetch(new URL(/* @vite-ignore */ "./nepal.json.gz", import.meta.url));
  if (!response.ok) throw new Error("Terrain data unavailable");
  const data = await response.blob();
  const header = new Uint8Array(await data.slice(0, 2).arrayBuffer());
  // Some static servers transparently decompress .gz assets.
  if (header[0] !== 31 || header[1] !== 139) return JSON.parse(await data.text());
  return new Response(data.stream().pipeThrough(new DecompressionStream("gzip"))).json();
}

const reliefColors = [
  [0, new Color("#b1be90")],
  [900, new Color("#819c70")],
  [2600, new Color("#789780")],
  [4200, new Color("#ada99b")],
  [5700, new Color("#d6d3c4")],
  [6800, new Color("#faf9f0")],
] as const;

function elevationColor(metres: number, target: Color) {
  for (let i = 1; i < reliefColors.length; i++) {
    const [upper, b] = reliefColors[i], [lower, a] = reliefColors[i - 1];
    if (metres <= upper) return target.copy(a).lerp(b, Math.max(0, (metres - lower) / (upper - lower)));
  }
  return target.copy(reliefColors[reliefColors.length - 1][1]);
}

function buildProvince(raw: ProvinceMesh, divisor: number) {
  const xyz = new Float32Array(raw.vertices.length);
  const rgb = new Float32Array(xyz.length);
  const center = new Vector3(), scratch = new Color();
  for (let i = 0; i < xyz.length; i += 3) {
    const elevation = raw.vertices[i + 2];
    xyz[i] = east(raw.vertices[i] / divisor);
    xyz[i + 1] = elevation / 1000 * RELIEF;
    xyz[i + 2] = south(raw.vertices[i + 1] / divisor);
    elevationColor(elevation, scratch).toArray(rgb, i);
    center.x += xyz[i];
    center.z += xyz[i + 2];
  }
  center.multiplyScalar(3 / xyz.length);
  const position = new Float32BufferAttribute(xyz, 3);
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", position);
  geometry.setAttribute("color", new Float32BufferAttribute(rgb, 3));
  geometry.setIndex(raw.faces);
  geometry.computeVertexNormals();
  const land = new Mesh(
    geometry,
    new MeshLambertMaterial({ polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }),
  );
  const border = new BufferGeometry();
  border.setAttribute("position", position);
  border.setIndex(raw.outline);
  const line = new LineSegments(
    border,
    new LineBasicMaterial({ color: "#425a50", transparent: true, opacity: .75 }),
  );
  // The skirt closes the cross-section along the surveyed outline.
  const wallGeometry = new BufferGeometry();
  const wallXYZ: number[] = [];
  for (let i = 0; i < raw.outline.length; i += 2) {
    const a = raw.outline[i] * 3, b = raw.outline[i + 1] * 3;
    const topA = [xyz[a], xyz[a + 1], xyz[a + 2]], topB = [xyz[b], xyz[b + 1], xyz[b + 2]];
    const lowA = [xyz[a], -3, xyz[a + 2]], lowB = [xyz[b], -3, xyz[b + 2]];
    wallXYZ.push(...topA, ...lowA, ...topB, ...topB, ...lowA, ...lowB);
  }
  wallGeometry.setAttribute("position", new Float32BufferAttribute(wallXYZ, 3));
  wallGeometry.computeVertexNormals();
  const wall = new Mesh(wallGeometry, new MeshLambertMaterial({ color: "#607668", side: DoubleSide }));
  return { land, line, wall, center };
}

export async function createTerrain(
  stage: HTMLElement,
  selectProvince: (name: string) => void,
  selectStation: (name: string) => void,
  onLoss: () => void,
) {
  const raw = await loadMesh();
  const renderer = new WebGLRenderer({ antialias: true, alpha: true, powerPreference: "low-power" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const canvas = renderer.domElement;
  canvas.tabIndex = 0;
  canvas.setAttribute(
    "aria-label",
    "3D terrain of Nepal. Arrow keys rotate or tilt. Plus and minus zoom. Home resets the view.",
  );
  const labels = document.createElement("div");
  labels.className = "terrain-labels";
  labels.setAttribute("aria-hidden", "true");
  const tip = document.createElement("div");
  tip.className = "terrain-tooltip";
  tip.hidden = true;
  const compass = document.createElement("div");
  compass.className = "terrain-compass";
  compass.setAttribute("aria-hidden", "true");
  const needle = document.createElement("i");
  needle.textContent = "↑";
  compass.append("N", needle);
  stage.replaceChildren(canvas, labels, tip, compass);
  const scene = new Scene();
  scene.add(new AmbientLight(0xfffbef, 1.35));
  const sun = new DirectionalLight(0xfff5dd, 1.48);
  sun.position.set(-420, 850, -370);
  scene.add(sun);
  const camera = new OrthographicCamera(-500, 500, 330, -330, .5, 5000);
  const orbit = new OrbitControls(camera, canvas);
  orbit.enableDamping = false;
  orbit.enablePan = true;
  orbit.minPolarAngle = .05;
  orbit.maxPolarAngle = Math.PI * .47;
  orbit.minZoom = .65;
  orbit.maxZoom = 9;
  const ray = new Raycaster();
  const terrain = new Group();
  scene.add(terrain);
  const regions = Object.entries(raw.provinces).map(([name, record]) => {
    const region = buildProvince(record, raw.coordinateScale);
    region.land.name = name;
    terrain.add(region.land, region.wall, region.line);
    const label = document.createElement("span");
    label.textContent = name;
    labels.append(label);
    return { ...region, label, name };
  });
  const land = regions.map((r) => r.land);
  const groundCache = new Map<string, number>();
  function ground(x: number, z: number) {
    const key = x + "," + z;
    if (!groundCache.has(key)) {
      ray.set(new Vector3(x, 100, z), new Vector3(0, -1, 0));
      const hit = ray.intersectObjects(land, false)[0];
      // A station can fall just outside the simplified display outline.
      if (hit) groundCache.set(key, hit.point.y);
    }
    return groundCache.get(key);
  }
  for (const r of regions) r.center.y = (ground(r.center.x, r.center.z) ?? 12) + 6;

  const markerMaterial = new PointsMaterial({ size: 8, sizeAttenuation: false, vertexColors: true });
  markerMaterial.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      "#include <clipping_planes_fragment>",
      "#include <clipping_planes_fragment>\nfloat d=distance(gl_PointCoord,vec2(0.5)); if(d>0.49) discard;",
    )
      .replace(
        "#include <opaque_fragment>",
        "outgoingLight=mix(outgoingLight,vec3(0.06,0.09,0.08),smoothstep(0.33,0.48,d));\n#include <opaque_fragment>",
      );
  };
  const dots = new Points(new BufferGeometry(), markerMaterial);
  scene.add(dots);
  const highlighted = new Points(
    new BufferGeometry(),
    new PointsMaterial({ size: 15, sizeAttenuation: false, color: "#ffda75", depthTest: false }),
  );
  highlighted.material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      "#include <clipping_planes_fragment>",
      "#include <clipping_planes_fragment>\nfloat d=distance(gl_PointCoord,vec2(0.5)); if(d>0.49 || d<0.32) discard;",
    );
  };
  const highlightPosition = new Float32BufferAttribute([0, 0, 0], 3);
  highlighted.geometry.setAttribute("position", highlightPosition);
  highlighted.renderOrder = 2;
  scene.add(highlighted);
  highlighted.visible = false;
  let values: Data;
  let gauges: Gauge[] = [];
  let width = 0, height = 0, frame = 0, disposed = false;
  let selectedElevation: number | null = null;
  const projected = new Vector3();
  function draw() {
    frame = 0;
    if (disposed || !width || !height || !stage.offsetWidth) return;
    renderer.render(scene, camera);
    const angle = orbit.getAzimuthalAngle();
    needle.style.transform = "rotate(" +
      Math.atan2(Math.sin(angle), Math.cos(angle) * Math.cos(orbit.getPolarAngle())) + "rad)";
    for (const r of regions) {
      projected.copy(r.center).project(camera);
      r.label.style.left = (projected.x + 1) * width / 2 + "px";
      r.label.style.top = (1 - projected.y) * height / 2 + "px";
      r.label.hidden = !!values?.selected && r.name !== values.selected;
    }
  }
  function invalidate() {
    if (!frame && !disposed) frame = requestAnimationFrame(draw);
  }
  function resize() {
    width = stage.clientWidth;
    height = stage.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    const halfWidth = Math.max(452, 221 * width / height);
    camera.left = -halfWidth;
    camera.right = halfWidth;
    camera.top = halfWidth * height / width;
    camera.bottom = -camera.top;
    camera.updateProjectionMatrix();
    invalidate();
  }
  function fit() {
    orbit.target.set(0, 9, 0);
    camera.position.set(45, 810, 810);
    camera.zoom = 1;
    camera.updateProjectionMatrix();
    orbit.update();
    invalidate();
  }
  function rotate(azimuth: number, tilt = 0) {
    const offset = camera.position.clone().sub(orbit.target);
    const spherical = new Spherical().setFromVector3(offset);
    spherical.theta += azimuth;
    spherical.phi = Math.max(orbit.minPolarAngle, Math.min(orbit.maxPolarAngle, spherical.phi + tilt));
    camera.position.copy(orbit.target).add(offset.setFromSpherical(spherical));
    orbit.update();
    invalidate();
  }
  function zoom(factor: number) {
    camera.zoom = Math.max(orbit.minZoom, Math.min(orbit.maxZoom, camera.zoom * factor));
    camera.updateProjectionMatrix();
    invalidate();
  }
  function locate(station: string) {
    const i = gauges.findIndex((s) => s.station === station);
    highlighted.visible = i >= 0;
    if (i < 0) {
      selectedElevation = null;
      invalidate();
      return;
    }
    const point = new Vector3().fromBufferAttribute(dots.geometry.getAttribute("position"), i);
    highlightPosition.setXYZ(0, point.x, point.y, point.z);
    highlightPosition.needsUpdate = true;
    highlighted.geometry.computeBoundingSphere();
    const groundHeight = ground(east(gauges[i].longitude), south(gauges[i].latitude));
    selectedElevation = groundHeight === undefined ? null : groundHeight / RELIEF * 1000;
    invalidate();
  }
  function update(data: Data) {
    values = data;
    tip.hidden = true;
    for (const r of regions) {
      const dim = data.selected && data.selected !== r.name;
      const mat = r.land.material;
      if (mat.vertexColors !== data.climate) {
        mat.vertexColors = data.climate;
        mat.needsUpdate = true;
      }
      mat.color.set(data.climate ? "#ffffff" : data.colors[r.name]);
      if (dim) mat.color.lerp(new Color(data.climate ? "#abb3a5" : "#f1f1e7"), .58);
      r.line.material.color.set(data.selected === r.name ? "#9b441f" : "#43594e");
    }
    gauges = data.stations.filter((s) => !data.selected || s.province === data.selected);
    const positions: number[] = [], colors: number[] = [];
    for (const s of gauges) {
      const x = east(s.longitude), z = south(s.latitude);
      positions.push(x, (ground(x, z) ?? 0) + 2, z);
      colors.push(...new Color(s.color).toArray());
    }
    dots.geometry.dispose();
    dots.geometry = new BufferGeometry();
    dots.geometry.setAttribute("position", new Float32BufferAttribute(positions, 3));
    dots.geometry.setAttribute("color", new Float32BufferAttribute(colors, 3));
    dots.geometry.computeBoundingSphere();
    dots.visible = !!gauges.length;
    invalidate();
  }
  function hit(e: PointerEvent) {
    const bounds = canvas.getBoundingClientRect();
    const mouse = new Vector2(
      (e.clientX - bounds.left) / width * 2 - 1,
      1 - (e.clientY - bounds.top) / height * 2,
    );
    ray.setFromCamera(mouse, camera);
    ray.params.Points.threshold = (camera.right - camera.left) / width / camera.zoom * 6;
    const hit = ray.intersectObjects(dots.visible ? [dots, ...land] : land, false)[0];
    if (!hit) return null;
    if (hit.object === dots && hit.index !== undefined) {
      const station = gauges[hit.index];
      return {
        title: station.station + " · " + fmt.format(station.rain_mm) + " mm",
        station: station.station,
        province: station.province,
      };
    }
    const province = hit.object.name;
    return {
      title: province + " · " + fmt.format(values.counts[province]) + " " + values.noun,
      province,
      station: "",
    };
  }
  let start: { x: number; y: number; id: number } | null = null;
  const listeners = new AbortController();
  const opts = { signal: listeners.signal };
  canvas.addEventListener("pointerdown", (e) => {
    start = e.isPrimary ? { x: e.clientX, y: e.clientY, id: e.pointerId } : null;
    tip.hidden = true;
  }, opts);
  canvas.addEventListener("pointercancel", () => {
    start = null;
  }, opts);
  canvas.addEventListener("pointerup", (e) => {
    if (
      start && e.button === 0 && e.pointerId === start.id &&
      Math.hypot(e.clientX - start.x, e.clientY - start.y) < 4
    ) {
      const item = hit(e);
      if (item?.station) selectStation(item.station);
      else if (item) selectProvince(item.province);
    }
    start = null;
  }, opts);
  canvas.addEventListener("pointermove", (e) => {
    if (e.buttons || e.pointerType !== "mouse") return;
    const item = hit(e);
    tip.hidden = !item;
    if (item) {
      tip.textContent = item.title;
      tip.style.left = Math.max(2, Math.min(width - tip.offsetWidth - 3, e.offsetX + 12)) + "px";
      tip.style.top = Math.max(3, e.offsetY - 27) + "px";
    }
  }, opts);
  canvas.addEventListener("pointerleave", () => {
    tip.hidden = true;
  }, opts);
  canvas.addEventListener("keydown", (e) => {
    switch (e.key) {
      case "ArrowLeft":
        rotate(-.18);
        break;
      case "ArrowRight":
        rotate(.18);
        break;
      case "ArrowUp":
        rotate(0, -.12);
        break;
      case "ArrowDown":
        rotate(0, .12);
        break;
      case "+":
      case "=":
        zoom(1.25);
        break;
      case "-":
        zoom(.8);
        break;
      case "Home":
        fit();
        break;
      default:
        return;
    }
    e.preventDefault();
  }, opts);
  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    onLoss();
  }, opts);
  orbit.addEventListener("change", invalidate);
  const observer = new ResizeObserver(resize);
  observer.observe(stage);
  fit();
  resize();
  return {
    update,
    zoom,
    rotate,
    fit,
    locate,
    stationElevation: () => selectedElevation,
    dispose() {
      disposed = true;
      listeners.abort();
      observer.disconnect();
      orbit.dispose();
      cancelAnimationFrame(frame);
      for (const obj of [...regions.flatMap((r) => [r.land, r.line, r.wall]), dots, highlighted]) {
        obj.geometry.dispose();
        obj.material.dispose();
      }
      renderer.dispose();
      stage.replaceChildren();
    },
  };
}
