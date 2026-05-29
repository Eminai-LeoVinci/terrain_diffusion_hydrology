package com.github.xandergos.terraindiffusionmc.world.river;

/**
 * Global holder for the active {@link RiverProvider}.
 *
 * <p>Defaults to a no-op provider (no rivers) so that, until a routing-backed provider is
 * installed, enabling the Rivers toggle is completely inert — the carving density function and the
 * fluid picker both fall back to vanilla behaviour. Install a real provider once the river network
 * data source is wired up.</p>
 */
public final class Rivers {
    private static final RiverProvider NONE = (x, z) -> null;
    private static volatile RiverProvider provider = NONE;

    private Rivers() {}

    public static void setProvider(RiverProvider newProvider) {
        provider = (newProvider == null) ? NONE : newProvider;
    }

    public static RiverProvider provider() {
        return provider;
    }
}
