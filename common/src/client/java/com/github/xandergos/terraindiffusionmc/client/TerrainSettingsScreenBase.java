package com.github.xandergos.terraindiffusionmc.client;

import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig.HardwarePreset;
import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig.HardwareSettings;
import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig.SessionProfile;
import com.github.xandergos.terraindiffusionmc.pipeline.PipelineModels;
import com.github.xandergos.terraindiffusionmc.world.WorldScaleManager;
import com.github.xandergos.terraindiffusionmc.world.WorldScaleSelectionState;
import net.minecraft.ChatFormatting;
import net.minecraft.client.gui.components.AbstractSliderButton;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.EditBox;
import net.minecraft.client.gui.components.StringWidget;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.network.chat.Component;

import java.io.IOException;
import java.util.Locale;

/** Shared world-creation performance editor; version adapters only update the dimension type. */
public abstract class TerrainSettingsScreenBase extends Screen {
    private static final int FIELD_WIDTH = 92;
    private static final int FIELD_HEIGHT = 20;
    private static final int COLUMN_STEP = 107;
    private static final int ROW_STEP = 31;

    protected final Screen parentScreen;

    private EditBox scaleField;
    private EditBox deviceField;
    private EditBox sessionField;
    private EditBox decoderBatchField;
    private EditBox tileSizeField;
    private EditBox terrainCacheField;
    private EditBox terrainEntriesField;
    private EditBox tensorCacheField;
    private EditBox hydrologyWorkersField;
    private EditBox hydrologyInFlightField;
    private EditBox hydrologyCacheField;
    private EditBox hydrologyEntriesField;
    private EditBox diskCacheField;
    private StringWidget validationWidget;
    private ProfileSlider profileSlider;
    private boolean applyingPreset;

    protected TerrainSettingsScreenBase(Screen parentScreen) {
        super(Component.translatable("terrain-diffusion-mc.world_settings.title"));
        this.parentScreen = parentScreen;
    }

    @Override
    protected void init() {
        int centerX = width / 2;
        addRenderableWidget(new StringWidget(
                0, 6, width, 9, title, font));

        HardwareSettings current = TerrainDiffusionConfig.hardwareSettings();
        profileSlider = new ProfileSlider(centerX - 153, 20, 306, 20, matchingPreset(current));
        addRenderableWidget(profileSlider);
        addRenderableWidget(new StringWidget(
                0, 43, width, 9,
                Component.translatable("terrain-diffusion-mc.world_settings.profile_hint"), font));

        int firstX = centerX - 153;
        int firstY = 55;
        scaleField = addField(0, 0, firstX, firstY, "scale",
                Integer.toString(WorldScaleSelectionState.getPendingScaleOrDefault()));
        deviceField = addField(1, 0, firstX, firstY, "device", current.inferenceDevice());
        sessionField = addField(2, 0, firstX, firstY, "session", profileId(current.sessionProfile()));
        decoderBatchField = addField(0, 1, firstX, firstY, "decoder_batch",
                Integer.toString(current.decoderBatchSize()));
        tileSizeField = addField(1, 1, firstX, firstY, "tile_size",
                Integer.toString(current.tileSize()));
        terrainCacheField = addField(2, 1, firstX, firstY, "terrain_cache",
                Integer.toString(current.terrainCacheMib()));
        terrainEntriesField = addField(0, 2, firstX, firstY, "terrain_entries",
                Integer.toString(current.terrainCacheEntries()));
        tensorCacheField = addField(1, 2, firstX, firstY, "tensor_cache",
                Integer.toString(current.pipelineCacheMib()));
        hydrologyWorkersField = addField(2, 2, firstX, firstY, "hydrology_workers",
                Integer.toString(current.hydrologyWorkerThreads()));
        hydrologyInFlightField = addField(0, 3, firstX, firstY, "hydrology_active",
                Integer.toString(current.hydrologyMaxInFlight()));
        hydrologyCacheField = addField(1, 3, firstX, firstY, "hydrology_cache",
                Integer.toString(current.hydrologyCacheMib()));
        hydrologyEntriesField = addField(2, 3, firstX, firstY, "hydrology_entries",
                Integer.toString(current.hydrologyCacheEntries()));
        diskCacheField = addField(1, 4, firstX, firstY, "disk_cache",
                Integer.toString(current.hydrologyDiskCacheMib()));

        int buttonY = Math.max(220, height - 20);
        addRenderableWidget(Button.builder(Component.translatable("gui.done"), button -> saveAndClose())
                .bounds(centerX - 105, buttonY, 100, 20)
                .build());
        addRenderableWidget(Button.builder(Component.translatable("gui.cancel"), button -> onClose())
                .bounds(centerX + 5, buttonY, 100, 20)
                .build());
        validationWidget = new StringWidget(
                0, buttonY - 11, width, 9, Component.empty(), font);
        addRenderableWidget(validationWidget);
    }

    private EditBox addField(
            int column,
            int row,
            int firstX,
            int firstY,
            String translationSuffix,
            String value) {
        int x = firstX + column * COLUMN_STEP;
        int y = firstY + row * ROW_STEP;
        Component label = Component.translatable(
                "terrain-diffusion-mc.world_settings." + translationSuffix);
        addRenderableWidget(new StringWidget(x, y, FIELD_WIDTH, 9, label, font));
        EditBox field = new EditBox(font, x, y + 10, FIELD_WIDTH, FIELD_HEIGHT, label);
        field.setMaxLength(24);
        field.setValue(value);
        field.setResponder(ignored -> markCustom());
        addRenderableWidget(field);
        return field;
    }

    private void markCustom() {
        if (applyingPreset || profileSlider == null) return;
        profileSlider.markCustom();
        if (validationWidget != null) validationWidget.setMessage(Component.empty());
    }

    private void applyPreset(HardwarePreset preset) {
        HardwareSettings settings = preset.settings();
        applyingPreset = true;
        try {
            deviceField.setValue(settings.inferenceDevice());
            sessionField.setValue(profileId(settings.sessionProfile()));
            decoderBatchField.setValue(Integer.toString(settings.decoderBatchSize()));
            tileSizeField.setValue(Integer.toString(settings.tileSize()));
            terrainCacheField.setValue(Integer.toString(settings.terrainCacheMib()));
            terrainEntriesField.setValue(Integer.toString(settings.terrainCacheEntries()));
            tensorCacheField.setValue(Integer.toString(settings.pipelineCacheMib()));
            hydrologyWorkersField.setValue(Integer.toString(settings.hydrologyWorkerThreads()));
            hydrologyInFlightField.setValue(Integer.toString(settings.hydrologyMaxInFlight()));
            hydrologyCacheField.setValue(Integer.toString(settings.hydrologyCacheMib()));
            hydrologyEntriesField.setValue(Integer.toString(settings.hydrologyCacheEntries()));
            diskCacheField.setValue(Integer.toString(settings.hydrologyDiskCacheMib()));
        } finally {
            applyingPreset = false;
        }
        if (validationWidget != null) validationWidget.setMessage(Component.empty());
    }

    private void saveAndClose() {
        try {
            int selectedScale = parseInteger(scaleField, "World scale");
            if (selectedScale < 1 || selectedScale > WorldScaleManager.MAX_SCALE) {
                throw new IllegalArgumentException(
                        "World scale must be between 1 and " + WorldScaleManager.MAX_SCALE);
            }
            SessionProfile sessionProfile = SessionProfile.valueOf(
                    sessionField.getValue().trim().toUpperCase(Locale.ROOT));
            HardwareSettings settings = new HardwareSettings(
                    deviceField.getValue(),
                    sessionProfile,
                    parseInteger(decoderBatchField, "Decoder batch size"),
                    parseInteger(tileSizeField, "Tile size"),
                    parseInteger(terrainCacheField, "Terrain cache MiB"),
                    parseInteger(terrainEntriesField, "Terrain cache entries"),
                    parseInteger(tensorCacheField, "Tensor cache MiB"),
                    parseInteger(hydrologyWorkersField, "Hydrology workers"),
                    parseInteger(hydrologyInFlightField, "Hydrology active jobs"),
                    parseInteger(hydrologyCacheField, "Hydrology cache MiB"),
                    parseInteger(hydrologyEntriesField, "Hydrology cache entries"),
                    parseInteger(diskCacheField, "Disk cache MiB"));

            TerrainDiffusionConfig.applyHardwareSettings(settings);
            applyWorldHeightForScale(selectedScale);
            WorldScaleSelectionState.setPendingScale(selectedScale);
            PipelineModels.reconfigure();
            onClose();
        } catch (IllegalArgumentException exception) {
            validationWidget.setMessage(Component.literal(exception.getMessage()).withStyle(ChatFormatting.RED));
        } catch (IOException exception) {
            validationWidget.setMessage(Component.translatable(
                    "terrain-diffusion-mc.world_settings.save_error").withStyle(ChatFormatting.RED));
        }
    }

    private static int parseInteger(EditBox field, String name) {
        try {
            return Integer.parseInt(field.getValue().trim());
        } catch (NumberFormatException exception) {
            throw new IllegalArgumentException(name + " must be an integer", exception);
        }
    }

    private static int matchingPreset(HardwareSettings settings) {
        HardwarePreset[] presets = HardwarePreset.values();
        for (int index = 0; index < presets.length; index++) {
            if (presets[index].settings().equals(settings)) return index;
        }
        return -1;
    }

    private static String profileId(SessionProfile profile) {
        return profile.name().toLowerCase(Locale.ROOT);
    }

    @Override
    public void onClose() {
        if (minecraft != null) minecraft.setScreen(parentScreen);
    }

    protected abstract void applyWorldHeightForScale(int selectedScale);

    private final class ProfileSlider extends AbstractSliderButton {
        private int selectedPreset;
        private boolean custom;

        ProfileSlider(int x, int y, int width, int height, int initialPreset) {
            super(x, y, width, height, Component.empty(), initialPreset < 0 ? 0.5 : initialPreset / 2.0);
            selectedPreset = initialPreset < 0 ? 1 : initialPreset;
            custom = initialPreset < 0;
            updateMessage();
        }

        @Override
        protected void updateMessage() {
            if (custom) {
                setMessage(Component.translatable(
                        "terrain-diffusion-mc.world_settings.profile.custom"));
                return;
            }
            String profile = switch (selectedPreset) {
                case 0 -> "slow";
                case 2 -> "fast";
                default -> "balanced";
            };
            setMessage(Component.translatable(
                    "terrain-diffusion-mc.world_settings.profile." + profile));
        }

        @Override
        protected void applyValue() {
            selectedPreset = Math.max(0, Math.min(2, (int) Math.round(value * 2.0)));
            value = selectedPreset / 2.0;
            custom = false;
            applyPreset(HardwarePreset.values()[selectedPreset]);
            updateMessage();
        }

        void markCustom() {
            custom = true;
            updateMessage();
        }
    }
}
