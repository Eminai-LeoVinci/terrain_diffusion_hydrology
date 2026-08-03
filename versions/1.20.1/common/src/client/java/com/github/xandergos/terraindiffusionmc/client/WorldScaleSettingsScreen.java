package com.github.xandergos.terraindiffusionmc.client;

import com.mojang.serialization.Lifecycle;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.core.Holder;
import net.minecraft.core.HolderGetter;
import net.minecraft.core.MappedRegistry;
import net.minecraft.core.Registry;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.ResourceKey;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.dimension.LevelStem;
import net.minecraft.world.level.levelgen.WorldDimensions;

import java.util.LinkedHashMap;
import java.util.Map;

/** Minecraft 1.20 dimension adapter for the shared terrain settings screen. */
public final class WorldScaleSettingsScreen extends TerrainSettingsScreenBase {
    private static final String MOD_ID = "terrain-diffusion-mc";

    public WorldScaleSettingsScreen(Screen parentScreen) {
        super(parentScreen);
    }

    @Override
    public void render(GuiGraphics graphics, int mouseX, int mouseY, float partialTick) {
        renderBackground(graphics);
        super.render(graphics, mouseX, mouseY, partialTick);
    }

    @Override
    protected void applyWorldHeightForScale(int selectedScale) {
        if (!(parentScreen instanceof CreateWorldScreen createWorldScreen)) return;
        createWorldScreen.getUiState().updateDimensions((registryManager, dimensions) -> {
            WorldDimensions updated = updateOverworldDimensionType(
                    registryManager.lookupOrThrow(Registries.DIMENSION_TYPE), dimensions, selectedScale);
            return updated == null ? dimensions : updated;
        });
    }

    private static WorldDimensions updateOverworldDimensionType(
            HolderGetter<DimensionType> dimensionTypes,
            WorldDimensions dimensions,
            int selectedScale) {
        LevelStem overworld = dimensions.get(LevelStem.OVERWORLD).orElse(null);
        if (overworld == null) return null;
        ResourceKey<DimensionType> key = ResourceKey.create(
                Registries.DIMENSION_TYPE,
                new ResourceLocation(MOD_ID, "terrain_diffusion_scale_" + selectedScale));
        Holder.Reference<DimensionType> selectedType = dimensionTypes.get(key).orElse(null);
        if (selectedType == null) return null;

        Map<ResourceKey<LevelStem>, LevelStem> updated = new LinkedHashMap<>();
        dimensions.dimensions().entrySet().forEach(entry -> updated.put(entry.getKey(), entry.getValue()));
        updated.put(LevelStem.OVERWORLD, new LevelStem(selectedType, overworld.generator()));
        MappedRegistry<LevelStem> registry = new MappedRegistry<>(
                Registries.LEVEL_STEM, Lifecycle.stable(), false);
        updated.forEach((stemKey, stem) -> Registry.register(registry, stemKey, stem));
        return new WorldDimensions(registry);
    }
}
