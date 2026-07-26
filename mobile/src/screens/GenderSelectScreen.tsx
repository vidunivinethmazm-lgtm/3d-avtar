import { Ionicons } from '@expo/vector-icons';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { useState } from 'react';
import { StyleSheet, Text, TouchableOpacity, View } from 'react-native';

import { Card } from '../components/Card';
import { GradientButton } from '../components/GradientButton';
import { Header } from '../components/Header';
import { ScreenContainer } from '../components/ScreenContainer';
import type { RootStackParamList } from '../navigation/types';
import { BODY_ASSETS, DEFAULT_MEASUREMENTS } from '../services/avatarBuilder';
import { computeBodyScale } from '../services/bodyScaling';
import { colors, radii, spacing, typography } from '../theme';

type Props = NativeStackScreenProps<RootStackParamList, 'GenderSelect'>;

const OPTIONS: { value: 'female' | 'male'; label: string; icon: keyof typeof Ionicons.glyphMap }[] = [
  { value: 'female', label: 'Female', icon: 'female' },
  { value: 'male', label: 'Male', icon: 'male' },
];

export function GenderSelectScreen({ route, navigation }: Props) {
  const { avatar, avatarConfig, remoteAvatarUrl, remoteTextureUrl } = route.params;
  const [gender, setGender] = useState<'female' | 'male'>(avatarConfig.gender);

  function handleContinue() {
    const updatedConfig = {
      ...avatarConfig,
      gender,
      // avatar.body_shape was predicted server-side from the measurements
      // entered in ClassicSetupScreen's form (POST /api/avatars ->
      // build_avatar -> predict_body_shape), and already flows through
      // route.params - just reading it here, not re-deriving it.
      bodyAsset: BODY_ASSETS[gender][avatar.body_shape],
      features: { ...avatarConfig.features, gender },
      bodyScale: computeBodyScale(DEFAULT_MEASUREMENTS, gender, avatarConfig.features.faceShape),
    };

    navigation.navigate('AvatarCreator', { avatar, avatarConfig: updatedConfig, remoteAvatarUrl, remoteTextureUrl });
  }

  return (
    <ScreenContainer>
      <Header title="Choose your avatar" subtitle="Pick the avatar style you'd like to build." />

      <Card>
        <Text style={typography.heading}>Avatar gender</Text>
        <Text style={[typography.body, styles.helperText]}>
          This decides which body model and avatar page we'll build for you.
        </Text>

        <View style={styles.row}>
          {OPTIONS.map((option) => {
            const selected = gender === option.value;
            return (
              <TouchableOpacity
                key={option.value}
                style={[styles.option, selected && styles.optionSelected]}
                onPress={() => setGender(option.value)}
              >
                <Ionicons name={option.icon} size={32} color={selected ? colors.surface : colors.primary} />
                <Text style={[typography.body, styles.optionLabel, selected && styles.optionLabelSelected]}>
                  {option.label}
                </Text>
              </TouchableOpacity>
            );
          })}
        </View>
      </Card>

      <GradientButton title="Continue" onPress={handleContinue} />
    </ScreenContainer>
  );
}

const styles = StyleSheet.create({
  helperText: {
    marginTop: spacing.xs,
    marginBottom: spacing.md,
  },
  row: {
    flexDirection: 'row',
    gap: spacing.md,
  },
  option: {
    flex: 1,
    alignItems: 'center',
    gap: spacing.xs,
    paddingVertical: spacing.lg,
    borderRadius: radii.md,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: colors.surface,
  },
  optionSelected: {
    backgroundColor: colors.primary,
    borderColor: colors.primary,
  },
  optionLabel: {
    fontWeight: '700',
  },
  optionLabelSelected: {
    color: colors.surface,
  },
});
