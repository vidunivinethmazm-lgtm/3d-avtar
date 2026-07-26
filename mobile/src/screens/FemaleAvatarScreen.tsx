import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { useMemo, useState } from 'react';
import { StyleSheet, Text, TouchableOpacity, View } from 'react-native';

import { AvatarViewer3D } from '../components/AvatarViewer3D';
import { Card } from '../components/Card';
import { GradientButton } from '../components/GradientButton';
import { Header } from '../components/Header';
import { PillBadge } from '../components/PillBadge';
import { ProportionSliderRow } from '../components/ProportionSliderRow';
import { ScreenContainer } from '../components/ScreenContainer';
import { BODY_SHAPE_INFO } from '../data/bodyShapes';
import type { RootStackParamList } from '../navigation/types';
import { applyBodyAdjustments, DEFAULT_BODY_ADJUSTMENTS } from '../services/bodyScaling';
import { colors, radii, spacing, typography } from '../theme';
import type { BodyAdjustments, ProportionKey } from '../types';

type Props = NativeStackScreenProps<RootStackParamList, 'FemaleAvatar'>;

const PROPORTION_ROWS: { key: ProportionKey; label: string }[] = [
  { key: 'shoulderWidth', label: 'Shoulders' },
  { key: 'armLength', label: 'Arms' },
  { key: 'legLength', label: 'Legs' },
  { key: 'hipWidth', label: 'Hips / waist' },
];

export function FemaleAvatarScreen({ route, navigation }: Props) {
  const { avatar, avatarConfig, remoteAvatarUrl, remoteTextureUrl } = route.params;
  const shapeInfo = BODY_SHAPE_INFO[avatar.body_shape];
  const { features } = avatarConfig;

  const [adjustments, setAdjustments] = useState<BodyAdjustments>(DEFAULT_BODY_ADJUSTMENTS);
  const adjustedConfig = useMemo(
    () => applyBodyAdjustments(avatarConfig, adjustments),
    [avatarConfig, adjustments]
  );

  return (
    <ScreenContainer>
      <Header title="Your avatar" subtitle="Generated from your photo and measurements." />

      <Card style={styles.avatarCard}>
        <Text style={typography.label}>3D body model</Text>
        <AvatarViewer3D config={adjustedConfig} remoteAvatarUrl={remoteAvatarUrl} remoteTextureUrl={remoteTextureUrl} />
        <Text style={[typography.body, styles.spaced]}>Drag to rotate</Text>
      </Card>

      <Card>
        <View style={styles.sliderLabelRow}>
          <Text style={typography.label}>Customize body</Text>
          <TouchableOpacity onPress={() => setAdjustments(DEFAULT_BODY_ADJUSTMENTS)}>
            <Text style={[typography.label, styles.resetLink]}>Reset</Text>
          </TouchableOpacity>
        </View>
        {PROPORTION_ROWS.map(({ key, label }) => (
          <ProportionSliderRow
            key={key}
            label={label}
            value={adjustments.proportionOffsets[key]}
            min={-1}
            max={1}
            onValueChange={(value) =>
              setAdjustments((prev) => ({
                ...prev,
                proportionOffsets: { ...prev.proportionOffsets, [key]: value },
              }))
            }
          />
        ))}
      </Card>

      <Card>
        <Text style={typography.label}>Detected features</Text>
        <View style={[styles.row, styles.spaced]}>
          <PillBadge label={features.gender} color={colors.primary} textColor={colors.surface} />
          <PillBadge label={features.ageGroup} color={colors.primary} textColor={colors.surface} />
          <PillBadge label={features.faceShape} color={colors.primary} textColor={colors.surface} />
        </View>
        <View style={[styles.row, styles.spaced]}>
          <PillBadge label={features.hairStyle} color={colors.accent} textColor={colors.surface} />
          <PillBadge label={features.hairColor} color={colors.accent} textColor={colors.surface} />
          {features.eyeColor ? (
            <PillBadge label={`${features.eyeColor} eyes`} color={colors.accent} textColor={colors.surface} />
          ) : null}
          {features.facialHair && features.facialHair !== 'none' ? (
            <PillBadge label={features.facialHair} color={colors.accent} textColor={colors.surface} />
          ) : null}
        </View>
      </Card>

      <Card>
        <Text style={typography.label}>Body shape</Text>
        <Text style={[typography.heading, styles.spaced]}>{shapeInfo.title}</Text>
        <Text style={typography.body}>{shapeInfo.description}</Text>
        <PillBadge
          label={`${Math.round(avatar.body_shape_confidence * 100)}% match`}
          color={colors.primary}
          textColor={colors.surface}
          style={styles.spaced}
        />
      </Card>

      <Card style={styles.row}>
        <View style={[styles.swatch, { backgroundColor: avatar.skin_tone.hex }]} />
        <View style={styles.flexShrink}>
          <Text style={typography.label}>Skin tone match</Text>
          <Text style={[typography.heading, styles.spaced]}>{avatar.skin_tone.label}</Text>
          <Text style={typography.body}>{avatar.skin_tone.hex.toUpperCase()}</Text>
        </View>
      </Card>

      <GradientButton
        title="Finalize avatar"
        onPress={() =>
          navigation.navigate('FinalizedAvatar', {
            avatar,
            avatarConfig: applyBodyAdjustments(avatarConfig, adjustments),
            remoteAvatarUrl,
            remoteTextureUrl,
          })
        }
      />
      <GradientButton
        title="Start over"
        variant="accent"
        onPress={() => navigation.popToTop()}
      />
    </ScreenContainer>
  );
}

const styles = StyleSheet.create({
  avatarCard: {
    padding: spacing.sm,
    alignItems: 'center',
  },
  spaced: {
    marginTop: spacing.xs,
    marginBottom: spacing.xs,
  },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: spacing.md,
  },
  swatch: {
    width: 48,
    height: 48,
    borderRadius: radii.md,
    borderWidth: 1,
    borderColor: colors.border,
  },
  flexShrink: {
    flexShrink: 1,
  },
  sliderLabelRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  resetLink: {
    color: colors.primary,
  },
});
