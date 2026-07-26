import { Asset } from 'expo-asset';
import * as FileSystem from 'expo-file-system/legacy';
import { ExpoWebGLRenderingContext, GLView } from 'expo-gl';
import { Renderer, TextureLoader } from 'expo-three';
import { useEffect, useRef, useState } from 'react';
import { ActivityIndicator, PanResponder, Platform, StyleSheet, Text, View } from 'react-native';
import {
  AmbientLight,
  Box3,
  ClampToEdgeWrapping,
  Color,
  DataTexture,
  DirectionalLight,
  Group,
  LinearFilter,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  Object3D,
  OrthographicCamera,
  PerspectiveCamera,
  PlaneGeometry,
  SRGBColorSpace,
  Scene,
  Texture,
  Vector3,
  WebGLRenderTarget,
} from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

// `three`'s own `TextureLoader` decodes images via DOM APIs (`Image`,
// `URL.createObjectURL`) that don't exist in React Native's JS engine, so it
// silently fails to load `faceUri` on a phone (Expo Go / dev build) - the
// face texture never resolves even though no error surfaces. `expo-three`
// exports a patched `TextureLoader` that resolves the asset through
// `expo-asset-utils` and `Image.getSize`, uploading pixel data directly via
// `gl.texImage2D` - that's the one `buildHeadTexture` below needs.

import type { AvatarConfig, MorphTargetName } from '../types';
import { colors, radii, spacing, typography } from '../theme';

interface Props {
  /** Realistic avatar configuration from `services/avatarBuilder.ts`'s `buildAvatar()`. */
  config: AvatarConfig;
  /**
   * If set, a remote Avaturn-exported GLB URL. When present, this single GLB
   * is loaded and displayed as-is (centered/scaled/pivoted), and the local
   * body+tint+morph composition driven by `config` is skipped entirely.
   */
  remoteAvatarUrl?: string;
  /**
   * URL to the server-baked face texture PNG (`/api/avatars/<id>/face-texture.png`).
   * When present alongside `remoteAvatarUrl`, loaded directly via expo-three's
   * TextureLoader and applied to every mesh material — bypasses both the GLB's
   * embedded bufferView image (which three.js/GLTFLoader can't decode on native)
   * and the client-side WebGLRenderTarget compositing path (which breaks with
   * expo-gl@16 / three@0.166).
   */
  remoteTextureUrl?: string;
  /**
   * URLs of one or more garment `.glb`s (`/api/avatars/<id>/garment.glb?garment_id=...`,
   * see `garment_mesh.py`) — e.g. a t-shirt + pants worn together, or a single
   * dress. Each is built from the *same* body3d_params + height as the
   * avatar's own mesh, so it's already aligned in the same local space —
   * loaded and added as siblings of the body inside the same pivot `Group`,
   * no extra positioning needed. Their material is a flat `baseColorFactor`
   * (no embedded texture), so no TextureLoader work-around is needed here
   * the way `remoteTextureUrl` needs one.
   */
  garmentMeshUrls?: string[];
  /**
   * Texture atlas URLs parallel to `garmentMeshUrls` (same index, `null`/
   * missing entries mean "no texture for this garment" — e.g. the legacy
   * catalog garments, which are flat-color only). Loaded out-of-band via
   * expo-three's `TextureLoader` (same workaround `remoteTextureUrl` uses)
   * and applied to that garment's mesh, so an uploaded garment photo (e.g.
   * a red t-shirt) actually renders with its own photo instead of a flat
   * placeholder tint.
   */
  garmentTextureUrls?: (string | null | undefined)[];
  /**
   * Called once garment loading finishes, so screens like `WardrobeScreen`
   * can show a clear success/error state instead of silently leaving a
   * naked avatar on a failed load.
   */
  onGarmentStatus?: (status: 'ready' | 'error', message?: string) => void;
}

// Drag-to-rotate sensitivity: pixels of horizontal pan per radian.
const ROTATE_SPEED = 0.01;

async function loadGlbScene(source: number | string): Promise<Object3D> {
  let uri: string;
  if (typeof source === 'number') {
    const asset = Asset.fromModule(source);
    await asset.downloadAsync();
    uri = asset.localUri ?? asset.uri;
  } else {
    uri = source;
  }
  const gltf = await new GLTFLoader().loadAsync(uri);
  return gltf.scene;
}

/** Tints every mesh material in `root` with `rgb` (0-1). */
function applyTint(root: Object3D, rgb: [number, number, number]) {
  root.traverse((obj) => {
    if (!(obj instanceof Mesh)) return;

    const materials = Array.isArray(obj.material) ? obj.material : [obj.material];
    const tinted = materials.map((mat) => {
      const cloned = mat.clone() as MeshStandardMaterial;
      cloned.color.setRGB(rgb[0], rgb[1], rgb[2]);
      cloned.needsUpdate = true;
      return cloned;
    });

    obj.material = Array.isArray(obj.material) ? tinted : tinted[0];
  });
}

/** Re-tints `root`'s mesh material clones in place with `rgb` (0-1). Mutates
 * the clones `applyTint` already made - no new allocations, safe to call on
 * every slider-drag tick. */
function retintBody(root: Object3D, rgb: [number, number, number]) {
  root.traverse((obj) => {
    if (!(obj instanceof Mesh)) return;
    const materials = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const mat of materials) {
      const material = mat as MeshStandardMaterial;
      material.color.setRGB(rgb[0], rgb[1], rgb[2]);
      material.needsUpdate = true;
    }
  });
}

// Side length (px) of the composited head texture (matches the convention
// avatar_pipeline/model6_body3d/avatar_builder.py's _apply_face_texture uses
// for its equivalent server-side canvas).
const HEAD_TEXTURE_SIZE = 256;

// Fraction of HEAD_TEXTURE_SIZE the face photo occupies, centered - leaves a
// border of flat skin color so the photo blends into the surrounding head/
// body instead of reading as a hard-edged sticker.
const FACE_SCALE = 0.7;

let _radialAlphaMask: DataTexture | null = null;

/** A square, center-opaque/edge-transparent alpha mask (radial falloff),
 * used so the face photo's edges fade into the skin-tone background instead
 * of showing a hard rectangle. Built once and cached - it doesn't depend on
 * any per-avatar input. */
function getRadialAlphaMask(size = 128): DataTexture {
  if (_radialAlphaMask) return _radialAlphaMask;

  const data = new Uint8Array(size * size);
  const center = (size - 1) / 2;
  // Fully opaque inside ~60% of the radius, fading to transparent at the edge.
  const innerRadius = center * 0.6;
  const outerRadius = center;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dist = Math.hypot(x - center, y - center);
      const t = (dist - innerRadius) / (outerRadius - innerRadius);
      const alpha = 255 * (1 - Math.min(1, Math.max(0, t)));
      data[y * size + x] = alpha;
    }
  }

  const texture = new DataTexture(data, size, size, undefined, undefined, undefined, undefined, undefined, LinearFilter, LinearFilter);
  texture.needsUpdate = true;
  _radialAlphaMask = texture;
  return texture;
}

/**
 * Composites `faceUri`'s photo onto a `skinRgb`-colored square, feathered at
 * the edges, and renders the result to a texture sized for the body model's
 * head UV island (see model6_body3d's spherical head UV / single-texel body
 * UV scheme, mirrored here: the body's pinned UV texel at (0.95, 0.95) reads
 * the flat skin-color background, while the head's full-UV spherical
 * projection shows the centered face photo).
 *
 * Uses an offscreen Three.js render (orthographic camera + WebGLRenderTarget)
 * rather than a 2D canvas API, since none is available in this RN/Expo setup.
 */
async function buildHeadTexture(
  renderer: InstanceType<typeof Renderer>,
  faceUri: string,
  skinRgb: [number, number, number]
): Promise<Texture> {
  const faceTexture = await new TextureLoader().loadAsync(faceUri);
  faceTexture.wrapS = ClampToEdgeWrapping;
  faceTexture.wrapT = ClampToEdgeWrapping;

  const scene = new Scene();
  const camera = new OrthographicCamera(0, 1, 1, 0, -1, 1);

  const background = new Mesh(
    new PlaneGeometry(1, 1),
    new MeshBasicMaterial({ color: new Color(skinRgb[0], skinRgb[1], skinRgb[2]) })
  );
  background.position.set(0.5, 0.5, 0);
  scene.add(background);

  const facePlane = new Mesh(
    new PlaneGeometry(FACE_SCALE, FACE_SCALE),
    new MeshBasicMaterial({ map: faceTexture, alphaMap: getRadialAlphaMask(), transparent: true })
  );
  facePlane.position.set(0.5, 0.5, 0.1);
  scene.add(facePlane);

  const target = new WebGLRenderTarget(HEAD_TEXTURE_SIZE, HEAD_TEXTURE_SIZE);
  const prevTarget = renderer.getRenderTarget();
  renderer.setRenderTarget(target);
  renderer.render(scene, camera);
  renderer.setRenderTarget(prevTarget);

  return target.texture;
}

/** Applies a face texture to all meshes in `root`. MeshBasicMaterial renders
 * the texture without PBR lighting — body vertices are pinned to UV (0.95,0.95)
 * which samples the skin-tone corner of the texture, so the body stays
 * skin-colored while head vertices (UV ~0.5,0.5) show the face photo. */
function applyFaceTexture(root: Object3D, texture: Texture): number {
  let meshCount = 0;
  root.traverse((obj) => {
    if (!(obj instanceof Mesh)) return;
    meshCount++;
    const mat = new MeshBasicMaterial({ map: texture });
    mat.needsUpdate = true;
    obj.material = mat;
  });
  console.log(`[AvatarViewer3D] applyFaceTexture: applied to ${meshCount} meshes`);
  return meshCount;
}

/** Loads `textureUri` (downloading to a local file first on native, same as
 * `remoteTextureUrl`'s workaround) and applies it as every mesh's
 * `MeshBasicMaterial.map` in `root` — the garment-photo equivalent of
 * `applyFaceTexture`. Throws on failure so the caller can report a clear
 * per-garment error instead of silently leaving the flat placeholder tint. */
async function applyGarmentTexture(root: Object3D, textureUri: string): Promise<void> {
  let uri = textureUri;
  if (Platform.OS !== 'web') {
    const localPath = (FileSystem.cacheDirectory ?? '') + `garment_tex_${Date.now()}.png`;
    const dl = await FileSystem.downloadAsync(textureUri, localPath);
    if (dl.status !== 200) throw new Error(`HTTP ${dl.status}`);
    uri = dl.uri;
  }
  const texture = await new TextureLoader().loadAsync(uri);
  texture.colorSpace = SRGBColorSpace;
  texture.needsUpdate = true;

  root.traverse((obj) => {
    if (!(obj instanceof Mesh)) return;
    const mat = new MeshBasicMaterial({ map: texture });
    mat.needsUpdate = true;
    obj.material = mat;
  });
}

/** Sets morph-target influences on every mesh in `root` that has a populated
 * `morphTargetDictionary` (from gltf.meshes[0].extras.targetNames). No-op for
 * GLBs without morph targets. */
function applyBodyMorphs(root: Object3D, morphWeights: Record<MorphTargetName, number>) {
  root.traverse((obj) => {
    if (!(obj instanceof Mesh)) return;
    if (!obj.morphTargetDictionary || !obj.morphTargetInfluences) return;
    for (const [name, weight] of Object.entries(morphWeights) as [MorphTargetName, number][]) {
      const index = obj.morphTargetDictionary[name];
      if (index !== undefined) obj.morphTargetInfluences[index] = weight;
    }
  });
}

/** Centers `model` on the origin and wraps it in a `Group` ("pivot") scaled so
 * its largest dimension maps to 1.6 world units — shared by the body model
 * and a single remote Avaturn GLB. */
function centerAndPivot(model: Object3D): Group {
  const box = new Box3().setFromObject(model);
  const size = box.getSize(new Vector3());
  const center = box.getCenter(new Vector3());
  model.position.sub(center);

  const maxDim = Math.max(size.x, size.y, size.z) || 1;
  const pivot = new Group();
  pivot.add(model);
  pivot.scale.setScalar(1.6 / maxDim);
  return pivot;
}

/**
 * Renders a realistic GLB avatar built by `buildAvatar()`, tinted with the
 * wearer's detected skin color. Drag horizontally to spin the model around
 * its vertical axis. Face preview images are shown by the avatar screens in a
 * separate card, never as the 3D viewer background.
 */
export function AvatarViewer3D({
  config, remoteAvatarUrl, remoteTextureUrl, garmentMeshUrls, garmentTextureUrls, onGarmentStatus,
}: Props) {
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [texStatus, setTexStatus] = useState<string>('');
  const pivotRef = useRef<Group | null>(null);
  const committedRotationRef = useRef(0);
  const bodyRef = useRef<Object3D | null>(null);
  const garmentsRef = useRef<Object3D[]>([]);
  const rendererRef = useRef<InstanceType<typeof Renderer> | null>(null);

  const panResponder = useRef(
    PanResponder.create({
      onStartShouldSetPanResponder: () => true,
      onMoveShouldSetPanResponder: (_event, gesture) => Math.abs(gesture.dx) > 2,
      onPanResponderMove: (_event, gesture) => {
        const pivot = pivotRef.current;
        if (pivot) {
          pivot.rotation.y = committedRotationRef.current + gesture.dx * ROTATE_SPEED;
        }
      },
      onPanResponderRelease: (_event, gesture) => {
        committedRotationRef.current += gesture.dx * ROTATE_SPEED;
      },
    })
  ).current;

  const onContextCreate = async (gl: ExpoWebGLRenderingContext) => {
    const renderer = new Renderer({ gl });
    renderer.setSize(gl.drawingBufferWidth, gl.drawingBufferHeight);
    renderer.setClearColor(0x000000, 0);
    rendererRef.current = renderer;

    const scene = new Scene();
    const camera = new PerspectiveCamera(35, gl.drawingBufferWidth / gl.drawingBufferHeight, 0.1, 100);
    camera.position.set(0, 0, 3.2);

    scene.add(new AmbientLight(0xffffff, 0.7));
    const keyLight = new DirectionalLight(0xffffff, 0.9);
    keyLight.position.set(1.5, 3, 2);
    scene.add(keyLight);

    try {
      let model: Object3D;

      if (remoteAvatarUrl) {
        const remoteModel = await loadGlbScene(remoteAvatarUrl);
        if (remoteTextureUrl) {
          try {
            setTexStatus('Loading texture…');
            let texUri = remoteTextureUrl;
            if (Platform.OS !== 'web') {
              // On native, download to a local file:// URI first — expo-three's
              // TextureLoader can't reliably fetch http:// on device.
              const localPath = (FileSystem.cacheDirectory ?? '') + 'face_tex.png';
              const dl = await FileSystem.downloadAsync(remoteTextureUrl, localPath);
              if (dl.status !== 200) throw new Error(`HTTP ${dl.status}`);
              texUri = dl.uri;
            }
            const tex = await new TextureLoader().loadAsync(texUri);
            tex.colorSpace = SRGBColorSpace;
            tex.needsUpdate = true;
            console.log('[AvatarViewer3D] face texture loaded, applying...');
            const n = applyFaceTexture(remoteModel, tex);
            setTexStatus(n > 0 ? `Face texture applied (${n} mesh)` : 'Texture loaded but 0 meshes found');
          } catch (err) {
            console.error('[AvatarViewer3D] remote face texture load failed', err);
            setTexStatus(`Texture error: ${err instanceof Error ? err.message : String(err)}`);
          }
        }
        // Apply height and morph-target body scaling to the remote mesh too.
        // applyBodyMorphs is a no-op when the server GLB has no morph targets,
        // but height scale and body-type width scale always take effect.
        applyBodyMorphs(remoteModel, config.bodyScale.morphWeights);
        // Approximate shoulder/hip width from the bodyType weight (–1 slim → 1 plus).
        const widthScale = 1 + config.bodyScale.morphWeights.bodyType * 0.08;

        remoteModel.scale.y *= config.bodyScale.heightScale;
        remoteModel.scale.x *= widthScale;
        remoteModel.scale.z *= widthScale;
        bodyRef.current = remoteModel;

        if (garmentMeshUrls && garmentMeshUrls.length > 0) {
          // Each garment glb was built server-side from this same avatar's
          // body3d_params + height (see garment_mesh.build_garment_glb), so
          // it's already aligned with remoteModel in the same local space —
          // giving it the exact same scale keeps it tracking the body. Kept
          // in a separate `garmentsRef` (not folded into `bodyRef`) so
          // `applyFaceTexture`/`retintBody` below — which traverse
          // `bodyRef.current` — never touch the garments' flat-color material.
          const wrapper = new Group();
          wrapper.add(remoteModel);
          const loadedGarments: Object3D[] = [];
          let garmentError: string | undefined;
          for (const [index, url] of garmentMeshUrls.entries()) {
            try {
              const garmentModel = await loadGlbScene(url);
              garmentModel.scale.copy(remoteModel.scale);
              wrapper.add(garmentModel);
              loadedGarments.push(garmentModel);

              const textureUrl = garmentTextureUrls?.[index];
              if (textureUrl) {
                try {
                  await applyGarmentTexture(garmentModel, textureUrl);
                } catch (texErr) {
                  console.error('[AvatarViewer3D] garment texture load failed', textureUrl, texErr);
                  garmentError = `Garment texture failed to load: ${
                    texErr instanceof Error ? texErr.message : String(texErr)
                  }`;
                }
              }
            } catch (err) {
              console.error('[AvatarViewer3D] garment load failed', url, err);
              garmentError = `Garment model failed to load: ${err instanceof Error ? err.message : String(err)}`;
            }
          }
          garmentsRef.current = loadedGarments;
          model = wrapper;
          onGarmentStatus?.(garmentError ? 'error' : 'ready', garmentError);
        } else {
          model = remoteModel;
        }
      } else {
        const [body, hair] = await Promise.all([
          loadGlbScene(config.bodyAsset),
          loadGlbScene(config.hairAsset),
        ]);

        if (config.faceTextureUri) {
          try {
            const headTexture = await buildHeadTexture(renderer, config.faceTextureUri, config.skinColor);
            applyFaceTexture(body, headTexture);
          } catch (err) {
            // Face photo failed to load/composite (e.g. bad URI) - fall back
            // to a flat tint rather than leaving the body untextured.
            console.error('[AvatarViewer3D] face compositing failed for local body', err);
            applyTint(body, config.skinColor);
          }
        } else {
          applyTint(body, config.skinColor);
        }
        const [hr, hg, hb] = config.features.hairRgb;
        applyTint(hair, [hr / 255, hg / 255, hb / 255]);
        applyBodyMorphs(body, config.bodyScale.morphWeights);
        body.scale.y *= config.bodyScale.heightScale;
        hair.scale.y *= config.bodyScale.heightScale;
        bodyRef.current = body;

        const group = new Group();
        group.add(body);
        group.add(hair);
        model = group;
      }

      // Pivot scale (1.6 / bounding-box max dimension) is computed once here
      // from the model's INITIAL geometry. Live morph/height updates from
      // body-customization sliders (see the effect below) change the mesh's
      // actual bounding box but don't recompute this scale, so the avatar may
      // appear marginally larger/smaller at slider extremes. Acceptable for a
      // live-preview control; recomputing would mean re-parenting `model`
      // into a new pivot, which would also reset in-progress drag rotation.
      const pivot = centerAndPivot(model);
      scene.add(pivot);

      pivotRef.current = pivot;
      setStatus('ready');
    } catch (err) {
      console.error('[AvatarViewer3D] onContextCreate failed', err);
      setStatus('error');
    }

    const render = () => {
      requestAnimationFrame(render);
      renderer.render(scene, camera);
      gl.endFrameEXP();
    };
    render();
  };

  // Live-update the already-mounted body when `config` changes (e.g. from
  // body-customization sliders), without reloading GLBs. `status` is in the
  // deps so a config change that arrives before the initial load finishes
  // (bodyRef still null) is picked up once loading completes.
  useEffect(() => {
    const body = bodyRef.current;
    if (!body) return;

    applyBodyMorphs(body, config.bodyScale.morphWeights);
    body.scale.y = config.bodyScale.heightScale;

    if (remoteAvatarUrl) {
      const widthScale = 1 + config.bodyScale.morphWeights.bodyType * 0.08;
      body.scale.x = widthScale;
      body.scale.z = widthScale;
      for (const garment of garmentsRef.current) {
        garment.scale.copy(body.scale);
      }
      return;
    }

    // A skin-tone slider change must re-bake the head texture's background
    // (not just the body's flat color), since the face photo and the rest
    // of the head/body share the same baked texture. retintBody's plain
    // color set would only affect the no-face-detected fallback path.
    const renderer = rendererRef.current;
    if (config.faceTextureUri && renderer) {
      buildHeadTexture(renderer, config.faceTextureUri, config.skinColor)
        .then((texture) => applyFaceTexture(body, texture))
        .catch((err) => {
          console.error('[AvatarViewer3D] face compositing failed on config update', err);
          retintBody(body, config.skinColor);
        });
    } else {
      retintBody(body, config.skinColor);
    }
  }, [remoteAvatarUrl, config.bodyScale, config.skinColor, config.faceTextureUri, status]);

  const glView = <GLView style={styles.glView} onContextCreate={onContextCreate} />;

  return (
    <View style={styles.container} {...panResponder.panHandlers}>
      {glView}
      {status !== 'ready' && (
        <View style={styles.overlay} pointerEvents="none">
          {status === 'loading' ? (
            <ActivityIndicator color={colors.primary} />
          ) : (
            <Text style={typography.body}>Couldn't load the 3D model.</Text>
          )}
        </View>
      )}
      {texStatus ? (
        <View style={styles.texOverlay} pointerEvents="none">
          <Text style={styles.texStatus}>{texStatus}</Text>
        </View>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    width: '100%',
    aspectRatio: 1,
    borderRadius: radii.md,
    overflow: 'hidden',
    backgroundColor: colors.background,
  },
  glView: {
    flex: 1,
  },
  overlay: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    alignItems: 'center',
    justifyContent: 'center',
    padding: spacing.md,
  },
  texOverlay: {
    position: 'absolute',
    bottom: 4,
    left: 4,
    right: 4,
  },
  texStatus: {
    fontSize: 10,
    color: '#fff',
    backgroundColor: 'rgba(0,0,0,0.55)',
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 4,
    overflow: 'hidden',
  },
});
