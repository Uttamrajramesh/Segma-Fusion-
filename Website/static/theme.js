(() => {
    const root = document.documentElement;
    const STORAGE_KEY = "segma-theme";
    const toggles = document.querySelectorAll("[data-theme-toggle]");

    function currentTheme() {
        return root.getAttribute("data-theme") === "dark" ? "dark" : "light";
    }

    function applyTheme(theme, persist) {
        const dark = theme === "dark";

        root.setAttribute("data-theme", dark ? "dark" : "light");
        root.style.colorScheme = dark ? "dark" : "light";

        toggles.forEach((button) => {
            const label = dark ? "Switch to light theme" : "Switch to dark theme";
            button.setAttribute("aria-label", label);
            button.setAttribute("title", label);
            button.setAttribute("aria-pressed", dark ? "true" : "false");
        });

        const meta = document.querySelector('meta[name="theme-color"]');
        if (meta) {
            meta.setAttribute("content", dark ? "#07050f" : "#fbfaff");
        }

        if (persist) {
            try {
                localStorage.setItem(STORAGE_KEY, dark ? "dark" : "light");
            } catch (error) {
                /* Storage can be unavailable in private modes. */
            }
        }
    }

    applyTheme(currentTheme(), false);

    toggles.forEach((button) => {
        button.addEventListener("click", () => {
            applyTheme(currentTheme() === "dark" ? "light" : "dark", true);
        });
    });

    window.addEventListener("storage", (event) => {
        if (
            event.key === STORAGE_KEY &&
            (event.newValue === "dark" || event.newValue === "light")
        ) {
            applyTheme(event.newValue, false);
        }
    });

    window.SegmaTheme = {
        apply: applyTheme,
        toggle: () => applyTheme(currentTheme() === "dark" ? "light" : "dark", true)
    };
})();
