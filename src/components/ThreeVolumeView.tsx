import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import type { DeviceTelemetryState, ModalityMode, VolumeFinding } from "../types/clinical.ts";

interface ThreeVolumeViewProps {
  device: DeviceTelemetryState | null;
  findings: VolumeFinding[];
  crosshairNorm: [number, number, number];
  modality: ModalityMode;
  showAeroPath: boolean;
  showRibs: boolean;
}

function normToScene(nx: number, ny: number, nz: number): [number, number, number] {
  // Patient Right (nx < 0.5) appears on Image Left (-X in Three.js view looking along -Z)
  return [(nx - 0.5) * 4.4, (nz - 0.5) * 3.8, (ny - 0.5) * 3.6];
}

export default function ThreeVolumeView({
  device,
  findings,
  crosshairNorm,
  modality,
  showAeroPath,
  showRibs,
}: ThreeVolumeViewProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [contextLost, setContextLost] = useState(false);

  const stateRef = useRef({
    device,
    crosshairNorm,
    modality,
    showAeroPath,
    showRibs,
  });
  stateRef.current = { device, crosshairNorm, modality, showAeroPath, showRibs };

  const requestRenderRef = useRef<() => void>(() => {});
  const sceneObjectsRef = useRef<{
    airwayGroup?: THREE.Group;
    ribGroup?: THREE.Group;
    slicePlanesGroup?: THREE.Group;
    axialPlane?: THREE.Mesh;
    coronalPlane?: THREE.Mesh;
    sagittalPlane?: THREE.Mesh;
    tipMesh?: THREE.Mesh;
    catheterLine?: THREE.Mesh;
    catheterMaterial?: THREE.MeshPhysicalMaterial;
    targetHalo?: THREE.Mesh;
  }>({});

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = (() => {
      try {
        const probe = document.createElement("canvas").getContext("webgl2");
        if (!probe) return true;
        const ext = probe.getExtension("WEBGL_debug_renderer_info");
        const param = ext ? ext.UNMASKED_RENDERER_WEBGL : probe.RENDERER;
        const gpu = String(probe.getParameter(param));
        probe.getExtension("WEBGL_lose_context")?.loseContext();
        return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
      } catch {
        return true;
      }
    })();

    const width = Math.max(container.clientWidth, 320);
    const height = Math.max(container.clientHeight, 260);

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: "high-performance",
      alpha: false,
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.1;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(renderer.domElement);

    const onLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const onRestored = () => {
      setContextLost(false);
    };
    renderer.domElement.addEventListener("webglcontextlost", onLost);
    renderer.domElement.addEventListener("webglcontextrestored", onRestored);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x091322);
    scene.fog = new THREE.FogExp2(0x091322, 0.05);

    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 60);
    camera.position.set(0, 0.7, 6.2);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.07;
    controls.minDistance = 2.6;
    controls.maxDistance = 11.5;

    // 3-point clinical studio lighting
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x0f172a, 0.7);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff7ed, 1.85);
    keyLight.position.set(4.5, 6.0, 5.0);
    if (!isSoftwareGl) {
      keyLight.castShadow = true;
      keyLight.shadow.bias = -0.0005;
      keyLight.shadow.normalBias = 0.02;
    }
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.9);
    rimLight.position.set(-5.0, 2.0, -4.0);
    scene.add(rimLight);

    // Subtle calibration floor grid
    const grid = new THREE.GridHelper(9, 18, 0x1e3a5f, 0x0f1e33);
    grid.position.y = -2.2;
    scene.add(grid);

    const disposables: { dispose: () => void }[] = [];

    // 1. Composite AeroPath Bronchial Airway Tree
    const airwayGroup = new THREE.Group();
    const airwayMat = new THREE.MeshPhysicalMaterial({
      color: 0x38bdf8,
      roughness: 0.35,
      metalness: 0.08,
      clearcoat: 0.45,
      transparent: true,
      opacity: 0.52,
      depthWrite: false,
    });
    disposables.push(airwayMat);

    const airwayPaths: [number, number, number][][] = [
      [
        [0.5, 0.48, 0.95],
        [0.5, 0.48, 0.58],
      ],
      [
        [0.5, 0.48, 0.58],
        [0.38, 0.48, 0.56],
        [0.29, 0.45, 0.63],
      ],
      [
        [0.38, 0.48, 0.56],
        [0.31, 0.56, 0.33],
      ],
      [
        [0.5, 0.48, 0.58],
        [0.66, 0.49, 0.5],
        [0.72, 0.44, 0.64],
      ],
    ];
    airwayPaths.forEach((pts, idx) => {
      const curve = new THREE.CatmullRomCurve3(pts.map((p) => new THREE.Vector3(...normToScene(p[0], p[1], p[2]))));
      const geo = new THREE.TubeGeometry(curve, 24, idx === 0 ? 0.14 : 0.085, 12, false);
      disposables.push(geo);
      const mesh = new THREE.Mesh(geo, airwayMat);
      mesh.renderOrder = 2;
      airwayGroup.add(mesh);
    });
    scene.add(airwayGroup);
    sceneObjectsRef.current.airwayGroup = airwayGroup;

    // 2. Pulmonary Vasculature (Arterial Trunk + Branches)
    const vesselMat = new THREE.MeshPhysicalMaterial({
      color: 0xf43f5e,
      roughness: 0.28,
      metalness: 0.12,
      clearcoat: 0.6,
      transparent: true,
      opacity: 0.68,
    });
    disposables.push(vesselMat);
    const vesselPaths: [number, number, number][][] = [
      [
        [0.52, 0.4, 0.5],
        [0.52, 0.62, 0.82],
      ],
      [
        [0.52, 0.42, 0.49],
        [0.34, 0.43, 0.54],
      ],
      [
        [0.52, 0.42, 0.49],
        [0.68, 0.47, 0.52],
      ],
    ];
    vesselPaths.forEach((pts) => {
      const curve = new THREE.CatmullRomCurve3(pts.map((p) => new THREE.Vector3(...normToScene(p[0], p[1], p[2]))));
      const geo = new THREE.TubeGeometry(curve, 20, 0.095, 12, false);
      disposables.push(geo);
      scene.add(new THREE.Mesh(geo, vesselMat));
    });

    // 3. Thoracic Ribcage & Spine Reference Rings
    const ribGroup = new THREE.Group();
    const ribMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      roughness: 0.62,
      metalness: 0.15,
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
    });
    disposables.push(ribMat);
    for (let i = 0; i < 6; i++) {
      const zNorm = 0.22 + (i / 5) * 0.56;
      const geo = new THREE.TorusGeometry(1.78 - Math.abs(i - 2.5) * 0.08, 0.032, 8, 44);
      disposables.push(geo);
      const ring = new THREE.Mesh(geo, ribMat);
      ring.rotation.x = Math.PI / 2;
      ring.scale.set(1.0, 0.78, 1.0);
      ring.position.y = (zNorm - 0.5) * 3.8;
      ribGroup.add(ring);
    }
    scene.add(ribGroup);
    sceneObjectsRef.current.ribGroup = ribGroup;

    // 4. Target Pulmonary Nodule + AeroPath Finding Halo
    const primaryFinding = findings[0] ?? {
      centerNorm: [0.28, 0.44, 0.64] as [number, number, number],
    };
    const [tx, ty, tz] = normToScene(
      primaryFinding.centerNorm[0],
      primaryFinding.centerNorm[1],
      primaryFinding.centerNorm[2],
    );
    const noduleGeo = new THREE.SphereGeometry(0.22, 24, 24);
    const noduleMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      emissive: 0x78350f,
      emissiveIntensity: 0.55,
      roughness: 0.35,
      metalness: 0.1,
    });
    disposables.push(noduleGeo, noduleMat);
    const noduleMesh = new THREE.Mesh(noduleGeo, noduleMat);
    noduleMesh.position.set(tx, ty, tz);
    scene.add(noduleMesh);

    const haloGeo = new THREE.SphereGeometry(0.32, 18, 18);
    const haloMat = new THREE.MeshBasicMaterial({
      color: 0xfbbf24,
      wireframe: true,
      transparent: true,
      opacity: 0.35,
    });
    disposables.push(haloGeo, haloMat);
    const haloMesh = new THREE.Mesh(haloGeo, haloMat);
    haloMesh.position.set(tx, ty, tz);
    scene.add(haloMesh);
    sceneObjectsRef.current.targetHalo = haloMesh;

    // 5. Orthogonal MPR Reference Slice Planes
    const slicePlanesGroup = new THREE.Group();
    const axialGeo = new THREE.PlaneGeometry(4.4, 3.6);
    const coronalGeo = new THREE.PlaneGeometry(4.4, 3.8);
    const sagittalGeo = new THREE.PlaneGeometry(3.6, 3.8);
    const planeMatAx = new THREE.MeshBasicMaterial({
      color: 0x06b6d4,
      transparent: true,
      opacity: 0.08,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const planeMatCor = planeMatAx.clone();
    planeMatCor.color.setHex(0x818cf8);
    const planeMatSag = planeMatAx.clone();
    planeMatSag.color.setHex(0x10b981);
    disposables.push(axialGeo, coronalGeo, sagittalGeo, planeMatAx, planeMatCor, planeMatSag);

    const axialPlane = new THREE.Mesh(axialGeo, planeMatAx);
    axialPlane.rotation.x = Math.PI / 2;
    const coronalPlane = new THREE.Mesh(coronalGeo, planeMatCor);
    const sagittalPlane = new THREE.Mesh(sagittalGeo, planeMatSag);
    sagittalPlane.rotation.y = Math.PI / 2;

    slicePlanesGroup.add(axialPlane, coronalPlane, sagittalPlane);
    scene.add(slicePlanesGroup);
    sceneObjectsRef.current.slicePlanesGroup = slicePlanesGroup;
    sceneObjectsRef.current.axialPlane = axialPlane;
    sceneObjectsRef.current.coronalPlane = coronalPlane;
    sceneObjectsRef.current.sagittalPlane = sagittalPlane;

    // 6. Live Tracked Surgical Device (Tip + Steered Tube)
    const tipGeo = new THREE.ConeGeometry(0.08, 0.24, 16);
    tipGeo.rotateX(Math.PI / 2);
    const tipMat = new THREE.MeshPhysicalMaterial({
      color: 0xe2e8f0,
      metalness: 0.92,
      roughness: 0.16,
      clearcoat: 1.0,
      emissive: 0x06b6d4,
      emissiveIntensity: 0.4,
    });
    disposables.push(tipGeo, tipMat);
    const tipMesh = new THREE.Mesh(tipGeo, tipMat);
    scene.add(tipMesh);
    sceneObjectsRef.current.tipMesh = tipMesh;

    const catheterMat = new THREE.MeshPhysicalMaterial({
      color: 0x22d3ee,
      metalness: 0.78,
      roughness: 0.22,
      clearcoat: 0.8,
    });
    disposables.push(catheterMat);
    sceneObjectsRef.current.catheterMaterial = catheterMat;

    const initCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(...normToScene(0.5, 0.48, 0.9)),
      new THREE.Vector3(...normToScene(0.5, 0.48, 0.6)),
    ]);
    const catheterGeo = new THREE.TubeGeometry(initCurve, 24, 0.036, 10, false);
    const catheterMesh = new THREE.Mesh(catheterGeo, catheterMat);
    scene.add(catheterMesh);
    sceneObjectsRef.current.catheterLine = catheterMesh;

    let frameId = 0;
    let renderBusy = false;
    let renderDirty = false;
    const _vTip = new THREE.Vector3();
    const _vPrev = new THREE.Vector3();

    const afterDraw = (cb: () => void) => {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      const sync = gl.fenceSync?.(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        const status = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (status === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    };

    const syncDynamicScene = () => {
      const s = stateRef.current;
      if (sceneObjectsRef.current.airwayGroup) {
        sceneObjectsRef.current.airwayGroup.visible = s.showAeroPath;
      }
      if (sceneObjectsRef.current.ribGroup) {
        sceneObjectsRef.current.ribGroup.visible = s.showRibs;
      }
      const [cx, cy, cz] = normToScene(s.crosshairNorm[0], s.crosshairNorm[1], s.crosshairNorm[2]);
      if (sceneObjectsRef.current.axialPlane) sceneObjectsRef.current.axialPlane.position.y = cy;
      if (sceneObjectsRef.current.coronalPlane) sceneObjectsRef.current.coronalPlane.position.z = cz;
      if (sceneObjectsRef.current.sagittalPlane) sceneObjectsRef.current.sagittalPlane.position.x = cx;

      if (s.device && s.device.trajectoryHistory.length >= 2) {
        const pts = s.device.trajectoryHistory.map((p) => new THREE.Vector3(...normToScene(p[0], p[1], p[2])));
        const tipPt = pts[pts.length - 1];
        const prevPt = pts[pts.length - 2];
        _vTip.copy(tipPt);
        _vPrev.copy(prevPt);

        if (sceneObjectsRef.current.tipMesh) {
          sceneObjectsRef.current.tipMesh.position.copy(_vTip);
          sceneObjectsRef.current.tipMesh.lookAt(_vTip.clone().add(_vTip.clone().sub(_vPrev)));
        }
        if (sceneObjectsRef.current.catheterLine && sceneObjectsRef.current.catheterMaterial) {
          const oldGeo = sceneObjectsRef.current.catheterLine.geometry;
          const curve = new THREE.CatmullRomCurve3(pts);
          sceneObjectsRef.current.catheterLine.geometry = new THREE.TubeGeometry(curve, 24, 0.036, 10, false);
          oldGeo.dispose();
        }
      }
    };

    const requestRender = () => {
      if (renderBusy) {
        renderDirty = true;
        return;
      }
      renderBusy = true;
      frameId = requestAnimationFrame(() => {
        renderDirty = false;
        syncDynamicScene();
        controls.update();
        renderer.render(scene, camera);
        const done = () => {
          renderBusy = false;
          if (renderDirty) requestRender();
        };
        if (isSoftwareGl) afterDraw(done);
        else done();
      });
    };

    requestRenderRef.current = requestRender;
    controls.addEventListener("change", requestRender);

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(entry.contentRect.width, 100);
        const h = Math.max(entry.contentRect.height, 100);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
        requestRender();
      }
    });
    resizeObserver.observe(container);

    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }
    requestRender();

    return () => {
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      resizeObserver.disconnect();
      controls.removeEventListener("change", requestRender);
      controls.dispose();
      renderer.domElement.removeEventListener("webglcontextlost", onLost);
      renderer.domElement.removeEventListener("webglcontextrestored", onRestored);
      if (sceneObjectsRef.current.catheterLine) {
        sceneObjectsRef.current.catheterLine.geometry.dispose();
      }
      disposables.forEach((d) => d.dispose());
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  useEffect(() => {
    requestRenderRef.current();
  }, [device, crosshairNorm, modality, showAeroPath, showRibs]);

  if (contextLost) {
    return (
      <div className="flex h-full w-full items-center justify-center bg-[#060910] text-xs text-slate-400">
        WebGL context paused. Restoring 3D anatomical volume...
      </div>
    );
  }

  return (
    <div className="relative h-full w-full overflow-hidden bg-[#060910]">
      <div ref={mountRef} className="h-full w-full cursor-grab active:cursor-grabbing" />
      <div className="pointer-events-none absolute top-2.5 left-3 flex items-center gap-2 text-[11px] font-medium text-slate-300">
        <span className="font-mono text-cyan-400">3D VOLUME</span>
        <span className="text-slate-600">·</span>
        <span>Patient Right on Left</span>
      </div>
      <div className="pointer-events-none absolute bottom-2.5 left-3 flex items-center gap-3 text-[11px] font-mono text-slate-400">
        <span>Airway: Cyan</span>
        <span>Vessel: Crimson</span>
        <span>Target: Amber</span>
      </div>
    </div>
  );
}
