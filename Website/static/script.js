/* =========================================================
   SegmaFusion Lite — global UI behaviour
   ========================================================= */

(function () {
    "use strict";

    function ready(callback) {
        if (document.readyState === "loading") {
            document.addEventListener("DOMContentLoaded", callback);
        } else {
            callback();
        }
    }

    ready(function () {
        /* ---------- Mobile sidebar ---------- */

        var sidebar = document.getElementById("sidebar");
        var backdrop = document.getElementById("sidebarBackdrop");
        var menuButton = document.getElementById("menuButton");

        function setSidebar(open) {
            if (!sidebar || !backdrop) {
                return;
            }

            sidebar.classList.toggle("is-open", open);
            backdrop.classList.toggle("is-open", open);
            document.body.classList.toggle("sidebar-open", open);

            if (menuButton) {
                menuButton.setAttribute("aria-expanded", open ? "true" : "false");
                menuButton.setAttribute(
                    "aria-label",
                    open ? "Close navigation" : "Open navigation"
                );
            }
        }

        if (menuButton) {
            menuButton.addEventListener("click", function () {
                setSidebar(!sidebar.classList.contains("is-open"));
            });
        }

        if (backdrop) {
            backdrop.addEventListener("click", function () {
                setSidebar(false);
            });
        }

        document.addEventListener("keydown", function (event) {
            if (event.key === "Escape") {
                setSidebar(false);
            }
        });

        if (sidebar) {
            sidebar.addEventListener("click", function (event) {
                if (event.target.closest("a") && window.innerWidth <= 1024) {
                    setSidebar(false);
                }
            });
        }

        /* ---------- Flash messages ---------- */

        var flashStack = document.getElementById("flashStack");

        if (flashStack) {
            flashStack.addEventListener("click", function (event) {
                var close = event.target.closest(".flash-close");

                if (!close) {
                    return;
                }

                var flash = close.closest(".flash");

                if (flash) {
                    flash.remove();
                }
            });

            Array.prototype.forEach.call(
                flashStack.querySelectorAll(".flash-success, .flash-info"),
                function (flash) {
                    window.setTimeout(function () {
                        flash.style.opacity = "0";
                        flash.style.transform = "translateY(-4px)";
                        flash.style.transition = "opacity 0.3s ease, transform 0.3s ease";

                        window.setTimeout(function () {
                            flash.remove();
                        }, 320);
                    }, 6500);
                }
            );
        }

        /* ---------- Submit button feedback ---------- */

        document.addEventListener("submit", function (event) {
            var form = event.target;

            if (!(form instanceof HTMLFormElement) || event.defaultPrevented) {
                return;
            }

            var button = form.querySelector('button[type="submit"]');

            if (!button || button.disabled) {
                return;
            }

            // Let the browser build the request before disabling the button.
            window.setTimeout(function () {
                button.disabled = true;
                button.classList.add("is-loading");
            }, 0);
        });
    });
})();
