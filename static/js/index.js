document.addEventListener("DOMContentLoaded", () => {
  const header = document.querySelector(".site-header");
  const progress = document.querySelector(".scroll-progress");
  const navToggle = document.querySelector(".nav-toggle");
  const navLinks = document.querySelector(".nav-links");
  const copyButton = document.querySelector(".copy-button");

  const updateScroll = () => {
    const scrollTop = window.scrollY;
    const scrollable = document.documentElement.scrollHeight - window.innerHeight;
    header?.classList.toggle("scrolled", scrollTop > 16);
    if (progress) progress.style.width = `${scrollable > 0 ? (scrollTop / scrollable) * 100 : 0}%`;
  };

  updateScroll();
  window.addEventListener("scroll", updateScroll, { passive: true });

  navToggle?.addEventListener("click", () => {
    const open = navToggle.getAttribute("aria-expanded") === "true";
    navToggle.setAttribute("aria-expanded", String(!open));
    navToggle.setAttribute("aria-label", open ? "Open navigation" : "Close navigation");
    navLinks?.classList.toggle("open", !open);
  });

  navLinks?.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => {
      navToggle?.setAttribute("aria-expanded", "false");
      navToggle?.setAttribute("aria-label", "Open navigation");
      navLinks.classList.remove("open");
    });
  });

  copyButton?.addEventListener("click", async () => {
    const target = document.getElementById(copyButton.dataset.copyTarget);
    if (!target) return;
    try {
      await navigator.clipboard.writeText(target.innerText);
      const label = copyButton.querySelector("span");
      if (label) label.textContent = "Copied";
      copyButton.classList.add("copied");
      window.setTimeout(() => {
        if (label) label.textContent = "Copy";
        copyButton.classList.remove("copied");
      }, 1800);
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(target);
      selection.removeAllRanges();
      selection.addRange(range);
    }
  });
});
