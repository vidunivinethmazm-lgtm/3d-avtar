import { Ionicons } from '@expo/vector-icons';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import * as ImagePicker from 'expo-image-picker';
import { useState } from 'react';
import { ActivityIndicator, Image, ScrollView, StyleSheet, Switch, Text, TouchableOpacity, View } from 'react-native';

import {
  ApiError,
  fitGarment,
  getFittedGarmentMeshUrl,
  getFittedGarmentTextureUrl,
  getTryonBackPreviewUrl,
  getTryonFrontPreviewUrl,
} from '../api/client';
import { AvatarViewer3D } from '../components/AvatarViewer3D';
import { Card } from '../components/Card';
import { GradientButton } from '../components/GradientButton';
import { Header } from '../components/Header';
import { PillBadge } from '../components/PillBadge';
import { ScreenContainer } from '../components/ScreenContainer';
import type { RootStackParamList } from '../navigation/types';
import { colors, radii, spacing, typography } from '../theme';
import type { FitGarmentResponse, GarmentFitType, PickedPhoto, RegionScales } from '../types';

type Props = NativeStackScreenProps<RootStackParamList, 'Wardrobe'>;

const GARMENT_TYPES: { value: GarmentFitType; label: string; icon: keyof typeof Ionicons.glyphMap }[] = [
  { value: 'upper_body', label: 'Top', icon: 'shirt-outline' },
  { value: 'lower_body', label: 'Bottoms', icon: 'body-outline' },
  { value: 'dress', label: 'Dress', icon: 'woman-outline' },
];

const FEATURE_LABELS: Record<keyof FitGarmentResponse['garment_features'], string> = {
  shoulder_width: 'Shoulder width',
  chest_width: 'Chest width',
  waist_width: 'Waist width',
  hip_width: 'Hip width',
  sleeve_length: 'Sleeve length',
  garment_length: 'Garment length',
  neck_width: 'Neck width',
  hem_width: 'Hem width',
};

const SCALE_LABELS: Record<keyof RegionScales, string> = {
  shoulder_scale: 'Shoulder',
  chest_scale: 'Chest',
  waist_scale: 'Waist',
  hip_scale: 'Hip',
  sleeve_scale: 'Sleeve',
  length_scale: 'Length',
};

const PICKER_OPTIONS: Partial<ImagePicker.ImagePickerOptions> = {
  mediaTypes: ['images'],
  quality: 0.85,
};

export function WardrobeScreen({ route }: Props) {
  const { avatar, avatarConfig, remoteAvatarUrl, remoteTextureUrl } = route.params;

  const [garmentType, setGarmentType] = useState<GarmentFitType>('upper_body');
  const [frontPhoto, setFrontPhoto] = useState<ImagePicker.ImagePickerAsset | null>(null);
  const [backPhoto, setBackPhoto] = useState<ImagePicker.ImagePickerAsset | null>(null);
  // EXPERIMENTAL: "Experimental AI 3D fitting" toggle — opts into the
  // multiview_tryon research pipeline (see docs/multiview_tryon_setup.md).
  // Default off; "Standard fitting" (adaptive_template) is unchanged.
  const [experimentalMode, setExperimentalMode] = useState(false);
  const [personFrontPhoto, setPersonFrontPhoto] = useState<ImagePicker.ImagePickerAsset | null>(null);
  const [personBackPhoto, setPersonBackPhoto] = useState<ImagePicker.ImagePickerAsset | null>(null);
  const [fitting, setFitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<FitGarmentResponse | null>(null);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [garmentLoadStatus, setGarmentLoadStatus] = useState<'idle' | 'ready' | 'error'>('idle');
  const [garmentLoadError, setGarmentLoadError] = useState<string | null>(null);

  type PhotoSide = 'front' | 'back' | 'personFront' | 'personBack';
  const PHOTO_SETTERS: Record<PhotoSide, (asset: ImagePicker.ImagePickerAsset) => void> = {
    front: setFrontPhoto,
    back: setBackPhoto,
    personFront: setPersonFrontPhoto,
    personBack: setPersonBackPhoto,
  };

  async function pickPhoto(side: PhotoSide) {
    setError(null);
    const permission = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!permission.granted) {
      setError('Photo library permission is needed to choose a photo.');
      return;
    }
    const picked = await ImagePicker.launchImageLibraryAsync(PICKER_OPTIONS);
    if (picked.canceled || picked.assets.length === 0) return;
    PHOTO_SETTERS[side](picked.assets[0]);
  }

  function toPickedPhoto(asset: ImagePicker.ImagePickerAsset, name: string): PickedPhoto {
    return { uri: asset.uri, name: asset.fileName ?? name, type: asset.mimeType ?? 'image/jpeg' };
  }

  async function handleFit() {
    setError(null);
    if (!frontPhoto || !backPhoto) {
      setError('Please choose both a front and back photo of the garment.');
      return;
    }
    if (experimentalMode && (!personFrontPhoto || !personBackPhoto)) {
      setError('Experimental AI 3D fitting needs a front and back photo of yourself too.');
      return;
    }

    setFitting(true);
    setResult(null);
    setGarmentLoadStatus('idle');
    setGarmentLoadError(null);
    try {
      const response = await fitGarment(
        avatar.avatar_id,
        toPickedPhoto(frontPhoto, 'garment-front.jpg'),
        toPickedPhoto(backPhoto, 'garment-back.jpg'),
        garmentType,
        experimentalMode
          ? {
              pipelineMode: 'multiview_tryon',
              personFront: toPickedPhoto(personFrontPhoto!, 'person-front.jpg'),
              personBack: toPickedPhoto(personBackPhoto!, 'person-back.jpg'),
            }
          : undefined
      );
      setResult(response);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Could not fit this garment.');
    } finally {
      setFitting(false);
    }
  }

  function handleGarmentStatus(status: 'ready' | 'error', message?: string) {
    setGarmentLoadStatus(status);
    setGarmentLoadError(status === 'error' ? message ?? 'Could not display the fitted garment.' : null);
  }

  // PIVOT: when the multiview_tryon pipeline reconstructs a full avatar
  // (Unique3D), the returned mesh REPLACES the base avatar rather than
  // being overlaid onto it as a garment — feed its URLs into the viewer's
  // avatar slot instead of the garment-overlay slot in that case.
  const isFullAvatarReplacement = result?.is_full_avatar_replacement === true;
  const garmentMeshUrls = result && !isFullAvatarReplacement ? [getFittedGarmentMeshUrl(result)] : [];
  const garmentTextureUrls = result && !isFullAvatarReplacement ? [getFittedGarmentTextureUrl(result)] : [];
  const viewerAvatarUrl = isFullAvatarReplacement ? getFittedGarmentMeshUrl(result!) : remoteAvatarUrl;
  const viewerTextureUrl = isFullAvatarReplacement
    ? (getFittedGarmentTextureUrl(result!) ?? undefined)
    : remoteTextureUrl;

  return (
    <ScreenContainer>
      <Header
        title="Wardrobe"
        subtitle="Upload a front and back photo of a garment — it's automatically fitted to your 3D avatar."
      />

      <Card style={styles.avatarCard}>
        <AvatarViewer3D
          key={`${viewerAvatarUrl ?? 'none'}|${garmentMeshUrls.join('|')}`}
          config={avatarConfig}
          remoteAvatarUrl={viewerAvatarUrl}
          remoteTextureUrl={viewerTextureUrl}
          garmentMeshUrls={garmentMeshUrls}
          garmentTextureUrls={garmentTextureUrls}
          onGarmentStatus={handleGarmentStatus}
        />
        {fitting && (
          <View style={styles.wearingOverlay}>
            <ActivityIndicator color={colors.primary} />
            <Text style={styles.overlayText}>Fitting garment to your avatar…</Text>
          </View>
        )}
      </Card>

      {result && garmentLoadStatus === 'ready' && !result.is_mock && (
        <Card style={styles.successCard}>
          <Ionicons name="checkmark-circle" size={20} color={colors.primary} />
          <Text style={styles.successText}>
            {isFullAvatarReplacement ? 'Avatar reconstructed successfully' : 'Garment fitted successfully'}
          </Text>
        </Card>
      )}

      {result && garmentLoadStatus === 'ready' && result.is_mock && (
        <Card style={styles.previewCard}>
          <Ionicons name="construct-outline" size={20} color={colors.textMuted} />
          <Text style={styles.previewText}>
            {isFullAvatarReplacement
              ? "Preview only — IDM-VTON/Unique3D aren't configured, so this is a non-production placeholder " +
                'avatar, not a real reconstruction from your photos.'
              : "Preview only — Unique3D/Blender aren't configured, so this is a non-production placeholder fit, " +
                'not the final garment result.'}
          </Text>
        </Card>
      )}

      {result && garmentLoadStatus === 'error' && (
        <Card style={styles.warningCard}>
          <Text style={styles.warningText}>⚠ {garmentLoadError}</Text>
        </Card>
      )}

      <Card>
        <Text style={typography.heading}>Garment type</Text>
        <View style={styles.typeRow}>
          {GARMENT_TYPES.map((type) => {
            const selected = garmentType === type.value;
            return (
              <TouchableOpacity
                key={type.value}
                activeOpacity={0.85}
                onPress={() => setGarmentType(type.value)}
                style={[styles.typePill, selected && styles.typePillSelected]}
              >
                <Ionicons name={type.icon} size={18} color={selected ? colors.surface : colors.text} />
                <Text style={[typography.body, selected && styles.typePillTextSelected]}>{type.label}</Text>
              </TouchableOpacity>
            );
          })}
        </View>
      </Card>

      <Card>
        <Text style={typography.heading}>Garment photos</Text>
        <Text style={[typography.body, styles.helperText]}>
          Lay the garment flat (or on a hanger) against a plain background, front and back.
        </Text>

        <View style={styles.photoPickersRow}>
          <PhotoPicker label="Front" asset={frontPhoto} onPress={() => pickPhoto('front')} />
          <PhotoPicker label="Back" asset={backPhoto} onPress={() => pickPhoto('back')} />
        </View>
      </Card>

      <Card>
        <View style={styles.experimentalHeader}>
          <View style={{ flex: 1 }}>
            <Text style={typography.heading}>Experimental AI 3D fitting</Text>
            <Text style={[typography.body, styles.helperText]}>
              Research pipeline: generates a photo of you wearing the garment, then reconstructs and fits it in 3D.
              Leave off for standard fitting.
            </Text>
          </View>
          <Switch value={experimentalMode} onValueChange={setExperimentalMode} />
        </View>

        {experimentalMode && (
          <View style={styles.photoPickersRow}>
            <PhotoPicker label="You (front)" asset={personFrontPhoto} onPress={() => pickPhoto('personFront')} />
            <PhotoPicker label="You (back)" asset={personBackPhoto} onPress={() => pickPhoto('personBack')} />
          </View>
        )}
      </Card>

      {error ? <Text style={styles.error}>{error}</Text> : null}

      <GradientButton
        title={result ? 'Fit again' : 'Fit garment to avatar'}
        onPress={handleFit}
        loading={fitting}
        disabled={!frontPhoto || !backPhoto || (experimentalMode && (!personFrontPhoto || !personBackPhoto))}
      />

      {result?.pipeline_mode && (
        <Card style={styles.pipelineCard}>
          <Ionicons
            name={result.pipeline_mode === 'multiview_tryon' ? 'flask-outline' : 'shirt-outline'}
            size={18}
            color={colors.textMuted}
          />
          <Text style={styles.pipelineText}>
            {result.pipeline_mode === 'multiview_tryon'
              ? `Experimental AI 3D fitting (${result.is_real_3d_generation ? 'real' : 'mock'} 3D generation)`
              : 'Standard fitting'}
          </Text>
        </Card>
      )}

      {result?.pipeline_mode === 'multiview_tryon' && (getTryonFrontPreviewUrl(result) || getTryonBackPreviewUrl(result)) && (
        <Card>
          <Text style={typography.heading}>Virtual try-on preview</Text>
          <Text style={[typography.body, styles.helperText]}>
            Generated before 3D reconstruction — how the garment looks on you in 2D.
          </Text>
          <View style={styles.photoPickersRow}>
            {getTryonFrontPreviewUrl(result) && (
              <Image source={{ uri: getTryonFrontPreviewUrl(result)! }} style={styles.tryonPreview} />
            )}
            {getTryonBackPreviewUrl(result) && (
              <Image source={{ uri: getTryonBackPreviewUrl(result)! }} style={styles.tryonPreview} />
            )}
          </View>
        </Card>
      )}

      {result?.warnings && result.warnings.length > 0 && (
        <Card style={styles.warningCard}>
          {result.warnings.map((warning, index) => (
            <Text key={index} style={styles.warningText}>
              ⚠ {warning}
            </Text>
          ))}
        </Card>
      )}

      {result && (
        <Card>
          <TouchableOpacity
            activeOpacity={0.85}
            style={styles.detailsHeader}
            onPress={() => setDetailsOpen((open) => !open)}
          >
            <Text style={typography.heading}>Fitting details</Text>
            <Ionicons name={detailsOpen ? 'chevron-up' : 'chevron-down'} size={20} color={colors.textMuted} />
          </TouchableOpacity>

          {detailsOpen && (
            <View style={styles.detailsBody}>
              <Text style={[typography.label, styles.sectionLabel]}>
                Normalized garment features (proportions, not measurements)
              </Text>
              {(Object.keys(FEATURE_LABELS) as (keyof FitGarmentResponse['garment_features'])[]).map((key) => (
                <DetailRow key={key} label={FEATURE_LABELS[key]} value={result.garment_features[key]} />
              ))}

              {result.region_scales && (
                <>
                  <Text style={[typography.label, styles.sectionLabel, styles.sectionLabelSpaced]}>
                    Region-wise scale factors
                  </Text>
                  {(Object.keys(SCALE_LABELS) as (keyof RegionScales)[]).map((key) => (
                    <DetailRow key={key} label={SCALE_LABELS[key]} value={result.region_scales![key]} suffix="×" />
                  ))}
                </>
              )}
            </View>
          )}
        </Card>
      )}
    </ScreenContainer>
  );
}

function PhotoPicker({
  label,
  asset,
  onPress,
}: {
  label: string;
  asset: ImagePicker.ImagePickerAsset | null;
  onPress: () => void;
}) {
  return (
    <TouchableOpacity activeOpacity={0.85} onPress={onPress} style={styles.photoPicker}>
      {asset ? (
        <Image source={{ uri: asset.uri }} style={styles.photoPreview} />
      ) : (
        <View style={[styles.photoPreview, styles.photoPlaceholder]}>
          <Ionicons name="camera-outline" size={28} color={colors.textMuted} />
        </View>
      )}
      <PillBadge label={label} color={asset ? colors.primary : colors.border} textColor={asset ? '#FFFFFF' : colors.text} style={styles.photoLabel} />
    </TouchableOpacity>
  );
}

function DetailRow({ label, value, suffix }: { label: string; value: number; suffix?: string }) {
  return (
    <View style={styles.detailRow}>
      <Text style={typography.body}>{label}</Text>
      <Text style={[typography.body, styles.detailValue]}>
        {value.toFixed(2)}
        {suffix ?? ''}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  avatarCard: {
    padding: spacing.sm,
    alignItems: 'center',
  },
  wearingOverlay: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    alignItems: 'center',
    justifyContent: 'center',
    gap: spacing.sm,
    backgroundColor: 'rgba(0,0,0,0.15)',
  },
  overlayText: {
    color: colors.surface,
    fontWeight: '600',
  },
  typeRow: {
    flexDirection: 'row',
    gap: spacing.sm,
    marginTop: spacing.sm,
  },
  typePill: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: spacing.xs,
    paddingVertical: spacing.sm,
    borderRadius: radii.pill,
    borderWidth: 1,
    borderColor: colors.border,
  },
  typePillSelected: {
    backgroundColor: colors.primary,
    borderColor: colors.primary,
  },
  typePillTextSelected: {
    color: colors.surface,
  },
  helperText: {
    marginTop: spacing.xs,
    marginBottom: spacing.md,
  },
  photoPickersRow: {
    flexDirection: 'row',
    gap: spacing.md,
  },
  photoPicker: {
    flex: 1,
    alignItems: 'center',
    gap: spacing.xs,
  },
  photoPreview: {
    width: '100%',
    aspectRatio: 1,
    borderRadius: radii.md,
    backgroundColor: colors.background,
  },
  photoPlaceholder: {
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1,
    borderColor: colors.border,
    borderStyle: 'dashed',
  },
  photoLabel: {
    alignSelf: 'center',
  },
  experimentalHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.sm,
  },
  pipelineCard: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.sm,
  },
  pipelineText: {
    color: colors.textMuted,
    fontWeight: '600',
  },
  tryonPreview: {
    flex: 1,
    aspectRatio: 1,
    borderRadius: radii.md,
    backgroundColor: colors.background,
  },
  error: {
    color: colors.danger,
    fontWeight: '600',
    textAlign: 'center',
  },
  successCard: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.sm,
    borderColor: colors.primary,
    borderWidth: 1,
  },
  successText: {
    color: colors.primary,
    fontWeight: '600',
  },
  previewCard: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.sm,
    borderColor: colors.border,
    borderWidth: 1,
  },
  previewText: {
    flex: 1,
    color: colors.textMuted,
    fontWeight: '600',
  },
  warningCard: {
    borderColor: colors.danger,
    borderWidth: 1,
  },
  warningText: {
    color: colors.danger,
  },
  detailsHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  detailsBody: {
    marginTop: spacing.sm,
  },
  sectionLabel: {
    color: colors.textMuted,
    marginBottom: spacing.xs,
  },
  sectionLabelSpaced: {
    marginTop: spacing.md,
  },
  detailRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingVertical: spacing.xs,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: colors.border,
  },
  detailValue: {
    fontWeight: '600',
  },
});
