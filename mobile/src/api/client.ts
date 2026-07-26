import Constants from 'expo-constants';
import { Platform } from 'react-native';

import type {
  AiTryOnConfig,
  AiTryOnResponse,
  AvatarResponse,
  BodyShapePrediction,
  FaceCustomizationRequest,
  FitGarmentResponse,
  GarmentCatalogItem,
  GarmentFitType,
  Measurements,
  PickedPhoto,
  PipelineMode,
  WearGarmentResponse,
} from '../types';

/**
 * Resolves the Flask backend's base URL (see server/app.py).
 *
 * - `EXPO_PUBLIC_API_URL` always wins, if set (e.g. pointing at a deployed
 *   server).
 * - Otherwise, when running in Expo Go / a dev client, reuse the Metro
 *   bundler's host IP (`Constants.expoConfig.hostUri`) so a physical device
 *   on the same network can reach the backend running on the dev machine.
 * - Falls back to the Android emulator's host alias or `localhost`.
 */
function resolveApiBaseUrl(): string {
  const envUrl = process.env.EXPO_PUBLIC_API_URL;
  if (envUrl) return envUrl.replace(/\/$/, '');

  const hostUri = Constants.expoConfig?.hostUri;
  if (hostUri) {
    const host = hostUri.split(':')[0];
    if (host) return `http://${host}:5000`;
  }

  return Platform.OS === 'android' ? 'http://10.0.2.2:5000' : 'http://localhost:5000';
}

export const API_BASE_URL = resolveApiBaseUrl();

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = 'ApiError';
  }
}

async function handleResponse<T>(res: Response): Promise<T> {
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const message = (body && (body as { error?: string }).error) || res.statusText;
    throw new ApiError(res.status, message);
  }
  return body as T;
}

type UploadFile = PickedPhoto;

async function appendFile(form: FormData, field: string, file: UploadFile) {
  if (Platform.OS === 'web') {
    // The browser's FormData (used by react-native-web) needs a real Blob,
    // unlike React Native's FormData which accepts {uri, name, type}.
    const blob = await (await fetch(file.uri)).blob();
    form.append(field, blob, file.name);
  } else {
    form.append(field, file as unknown as Blob);
  }
}

export async function checkHealth(): Promise<{ status: string; mock: boolean }> {
  const res = await fetch(`${API_BASE_URL}/api/health`);
  return handleResponse(res);
}

/** Submits the email collected during onboarding (see `screens/EmailScreen`). */
export async function submitEmail(email: string): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/api/users/email`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email }),
  });
  await handleResponse<{ status: string }>(res);
}

export async function createAvatar(
  photo: UploadFile,
  measurements: Measurements
): Promise<AvatarResponse> {
  const form = new FormData();
  await appendFile(form, 'photo', photo);
  form.append('bust', measurements.bust);
  form.append('waist', measurements.waist);
  form.append('hips', measurements.hips);
  form.append('height', measurements.height);

  const res = await fetch(`${API_BASE_URL}/api/avatars`, {
    method: 'POST',
    body: form,
  });
  return handleResponse<AvatarResponse>(res);
}

/**
 * Runs Model 1's trained body-shape classifier directly on bust/waist/hips/
 * height (`POST /api/predict-body-shape`) - independent of
 * AVATAR_PIPELINE_MOCK, with no dependency on Models 3/4/6 (see
 * server/app.py's `_get_body_shape_artifacts`).
 */
export async function predictBodyShape(measurements: Measurements): Promise<BodyShapePrediction> {
  const res = await fetch(`${API_BASE_URL}/api/predict-body-shape`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(measurements),
  });
  return handleResponse<BodyShapePrediction>(res);
}

export async function getAvatar(avatarId: string): Promise<AvatarResponse> {
  const res = await fetch(`${API_BASE_URL}/api/avatars/${avatarId}`);
  return handleResponse<AvatarResponse>(res);
}

/** Resolves an `AvatarResponse.avatar_mesh_url` (e.g. `/api/avatars/<id>/mesh.glb`) to an absolute URL. */
export function getAvatarMeshUrl(avatar: AvatarResponse): string {
  return `${API_BASE_URL}${avatar.avatar_mesh_url}`;
}

/**
 * Sends the normalized facial-feature JSON derived from the guided capture
 * (see `services/facialFeatures.ts`) to rebuild the avatar's GLB mesh with
 * matching face proportions, skin tone, and hair color.
 */
export async function customizeFaceAvatar(
  avatarId: string,
  features: FaceCustomizationRequest
): Promise<{ avatar_mesh_url: string; face_texture_url?: string }> {
  const res = await fetch(`${API_BASE_URL}/api/avatars/${avatarId}/customize-face`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(features),
  });
  return handleResponse(res);
}

/** Lists the 3D garment catalog (`GET /api/garments`, see `garment_mesh.py`). */
export async function getGarments(): Promise<GarmentCatalogItem[]> {
  const res = await fetch(`${API_BASE_URL}/api/garments`);
  const body = await handleResponse<{ garments: GarmentCatalogItem[] }>(res);
  return body.garments;
}

/**
 * Builds a garment mesh shaped to this avatar's body (`POST
 * /api/avatars/<id>/wear`) and returns a URL to fetch its `.glb`.
 */
export async function wearGarment(avatarId: string, garmentId: string): Promise<WearGarmentResponse> {
  const res = await fetch(`${API_BASE_URL}/api/avatars/${avatarId}/wear`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ garment_id: garmentId }),
  });
  return handleResponse<WearGarmentResponse>(res);
}

/** Resolves a `WearGarmentResponse.garment_mesh_url` to an absolute URL. */
export function getGarmentMeshUrl(response: WearGarmentResponse): string {
  return `${API_BASE_URL}${response.garment_mesh_url}`;
}

/** EXPERIMENTAL — extra options for `fitGarment` when opting into the
 * `multiview_tryon` research pipeline. See `docs/multiview_tryon_setup.md`. */
export interface FitGarmentOptions {
  pipelineMode?: PipelineMode;
  /** Required by the backend when `pipelineMode === 'multiview_tryon'`. */
  personFront?: UploadFile;
  personBack?: UploadFile;
}

/**
 * Adaptive garment fitting (`POST /api/avatars/<id>/fit-garment`, see
 * `avatar_pipeline/model7_garment_fitting`): uploads a front + back photo of
 * a garment and fits it to this avatar's body via automatic feature
 * extraction + region-wise adaptive scaling. Replaces the fixed catalog
 * (`getGarments`/`wearGarment`) as the primary wardrobe flow.
 *
 * Pass `options.pipelineMode: 'multiview_tryon'` (plus `personFront`/
 * `personBack`) to opt into the EXPERIMENTAL research pipeline instead —
 * omitting `options` entirely reproduces the exact existing behavior.
 */
export async function fitGarment(
  avatarId: string,
  garmentFront: UploadFile,
  garmentBack: UploadFile,
  garmentType: GarmentFitType,
  options?: FitGarmentOptions
): Promise<FitGarmentResponse> {
  const form = new FormData();
  await appendFile(form, 'garment_front', garmentFront);
  await appendFile(form, 'garment_back', garmentBack);
  form.append('garment_type', garmentType);

  if (options?.pipelineMode) {
    form.append('pipeline_mode', options.pipelineMode);
  }
  if (options?.personFront) {
    await appendFile(form, 'person_front', options.personFront);
  }
  if (options?.personBack) {
    await appendFile(form, 'person_back', options.personBack);
  }

  const res = await fetch(`${API_BASE_URL}/api/avatars/${avatarId}/fit-garment`, {
    method: 'POST',
    body: form,
  });
  return handleResponse<FitGarmentResponse>(res);
}

/** Resolves a `FitGarmentResponse.garment_mesh_url` to an absolute URL. */
export function getFittedGarmentMeshUrl(response: FitGarmentResponse): string {
  return `${API_BASE_URL}${response.garment_mesh_url}`;
}

/** EXPERIMENTAL — resolves the front/back virtual-try-on preview URLs from a
 * `multiview_tryon` `FitGarmentResponse`, or `null` if not present (i.e. the
 * result came from `adaptive_template`). */
export function getTryonFrontPreviewUrl(response: FitGarmentResponse): string | null {
  return response.garment_tryon_front_url ? `${API_BASE_URL}${response.garment_tryon_front_url}` : null;
}

export function getTryonBackPreviewUrl(response: FitGarmentResponse): string | null {
  return response.garment_tryon_back_url ? `${API_BASE_URL}${response.garment_tryon_back_url}` : null;
}

/** Resolves a `FitGarmentResponse.garment_texture_url` to an absolute URL, or `null` if it has none. */
export function getFittedGarmentTextureUrl(response: FitGarmentResponse): string | null {
  return response.garment_texture_url ? `${API_BASE_URL}${response.garment_texture_url}` : null;
}

/**
 * Sends a person photo + one clothing photo to the AI try-on pipeline
 * (`POST /api/ai-tryon`, see `server/ai_tryon/`). Returns a `tryon_id` used
 * to fetch the generated 2D image and to request a 3D avatar.
 */
export async function createAiTryOn(
  personPhoto: UploadFile,
  clothingPhotos: UploadFile[]
): Promise<AiTryOnResponse> {
  const form = new FormData();
  await appendFile(form, 'person_photo', personPhoto);
  for (const clothingPhoto of clothingPhotos) {
    await appendFile(form, 'clothing_photo', clothingPhoto);
  }

  const res = await fetch(`${API_BASE_URL}/api/ai-tryon`, {
    method: 'POST',
    body: form,
  });
  return handleResponse<AiTryOnResponse>(res);
}

/** Resolves an `AiTryOnResponse.generated_image_url` to an absolute URL. */
export function getAiTryOnImageUrl(tryon: AiTryOnResponse): string {
  return `${API_BASE_URL}${tryon.generated_image_url}`;
}

/**
 * Fetches the AI try-on pipeline's runtime config (`GET /api/ai-tryon/config`)
 * - whether Gemini/image-to-3D are mocked, which provider/model is active,
 * and whether their API keys are set (never the key values themselves).
 */
export async function getAiTryOnConfig(): Promise<AiTryOnConfig> {
  const res = await fetch(`${API_BASE_URL}/api/ai-tryon/config`);
  return handleResponse<AiTryOnConfig>(res);
}

/**
 * Requests the image-to-3D step for a previously generated try-on image
 * (`POST /api/ai-tryon/<id>/avatar3d`). Returns the path to the generated
 * `.glb` avatar.
 */
export async function createAiAvatar3D(tryonId: string): Promise<{ avatar_mesh_url: string }> {
  const res = await fetch(`${API_BASE_URL}/api/ai-tryon/${tryonId}/avatar3d`, {
    method: 'POST',
  });
  return handleResponse(res);
}
