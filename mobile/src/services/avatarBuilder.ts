import type { AvatarConfig, AvatarFeatures, BodyShape, Measurements } from '../types';
import { computeBodyScale } from './bodyScaling';

/** Default hair GLB per gender. Female gets long straight hair; male gets short hair.
 * Metro requires static require() calls, so both are spelled out. */
export const HAIR_ASSETS: Record<'male' | 'female', number> = {
  female: require('../../assets/hair/long.glb'),
  male: require('../../assets/hair/short.glb'),
};

/** `assets/avatars/{gender}_{bodyShape}.glb` — one of the 10 MakeHuman
 * shape-variant base models (2 genders x 5 Model-1 body-shape classes; see
 * scripts/generate_makehuman_avatars.py's BODY_SHAPE_PRESETS +
 * scripts/bake_makehuman_morphs.py). Metro requires static `require()`
 * calls - the path can't be built dynamically from `gender`/`bodyShape` at
 * runtime, hence all 10 spelled out below. */
export const BODY_ASSETS: Record<'male' | 'female', Record<BodyShape, number>> = {
  male: {
    Hourglass: require('../../assets/avatars/male_Hourglass.glb'),
    Pear: require('../../assets/avatars/male_Pear.glb'),
    Apple: require('../../assets/avatars/male_Apple.glb'),
    Rectangle: require('../../assets/avatars/male_Rectangle.glb'),
    InvertedTriangle: require('../../assets/avatars/male_InvertedTriangle.glb'),
  },
  female: {
    Hourglass: require('../../assets/avatars/female_Hourglass.glb'),
    Pear: require('../../assets/avatars/female_Pear.glb'),
    Apple: require('../../assets/avatars/female_Apple.glb'),
    Rectangle: require('../../assets/avatars/female_Rectangle.glb'),
    InvertedTriangle: require('../../assets/avatars/female_InvertedTriangle.glb'),
  },
};

/** Used wherever a body shape hasn't been predicted yet (e.g. before the
 * measurement form is submitted) - Rectangle is the most visually neutral
 * of the 5 shapes, closest to the old single-mesh-per-gender default. */
export const DEFAULT_BODY_SHAPE: BodyShape = 'Rectangle';

/** Generic adult body measurements, used since the app no longer asks the
 * user to enter their own — proportions can be fine-tuned afterwards with
 * the avatar screens' "Customize body" sliders. */
export const DEFAULT_MEASUREMENTS: Measurements = {
  bust: '90',
  waist: '75',
  hips: '95',
  height: '165',
};

/**
 * Selects a gender + body-shape matched body model and derives the material
 * tints used to render a realistic avatar that resembles `features` (Step 5).
 *
 * `bodyShape` defaults to DEFAULT_BODY_SHAPE (Rectangle) when omitted - e.g.
 * the on-device-only GenderSelect flow, which never calls
 * `POST /api/predict-body-shape` and so has no real prediction to use.
 */
export function buildAvatar(
  features: AvatarFeatures,
  faceTextureUri: string | null,
  measurements: Measurements,
  bodyShape: BodyShape = DEFAULT_BODY_SHAPE
): AvatarConfig {
  return {
    gender: features.gender,
    bodyAsset: BODY_ASSETS[features.gender][bodyShape],
    hairAsset: HAIR_ASSETS[features.gender],
    skinColor: rgbToUnit(features.skinRgb),
    faceTextureUri,
    features,
    bodyScale: computeBodyScale(measurements, features.gender, features.faceShape),
  };
}

function rgbToUnit([r, g, b]: [number, number, number]): [number, number, number] {
  return [r / 255, g / 255, b / 255];
}
