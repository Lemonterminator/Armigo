/* ARMIGO showcase: language (zh / en) and theme (dark / light) preferences.
 *
 * Loaded on every page before the page's own script. Both choices persist in localStorage.
 * Theme: sets <html data-theme>; style.css (and home-light.css on the homepage) carry the tokens.
 * Language: English is the default. Page bodies are authored in Chinese and translated in place
 * from the dictionary in window.ARMIGO_EN (see en-home.js) by swapping Chinese text nodes and
 * attributes; switching back restores the originals. The title and description are in English in
 * the source, for search engines and link previews, with the Chinese in data-zh. Scripts that
 * render text at runtime call ARMIGO_PREFS.t(zh) and re-render on the "armigo:langchange" event.
 */
(function () {
  "use strict";

  var STORE_LANG = "armigo.lang";
  var STORE_THEME = "armigo.theme";
  var CJK = /[　-〿一-鿿＀-￯]/;
  var ATTRS = ["alt", "aria-label", "title", "placeholder"];

  function read(key, allowed, fallback) {
    try {
      var v = window.localStorage.getItem(key);
      return allowed.indexOf(v) >= 0 ? v : fallback;
    } catch (e) {
      return fallback;
    }
  }

  function write(key, val) {
    try {
      window.localStorage.setItem(key, val);
    } catch (e) {
      /* private mode: keep it for this page only */
    }
  }

  var state = {
    lang: read(STORE_LANG, ["zh", "en"], "en"),
    theme: read(STORE_THEME, ["dark", "light"], "dark"),
  };

  // Apply the theme before first paint (this script is loaded without defer in <head>).
  document.documentElement.setAttribute("data-theme", state.theme);

  // In English, keep the Chinese source text hidden until it is translated.
  var veil = null;
  if (state.lang === "en" && window.ARMIGO_EN) {
    document.documentElement.setAttribute("lang", "en");
    veil = document.createElement("style");
    veil.textContent = "body > * { visibility: hidden; }";
    document.head.appendChild(veil);
  }

  function norm(s) {
    return s.replace(/\s+/g, " ").trim();
  }

  function dict() {
    return window.ARMIGO_EN || null;
  }

  function t(zh) {
    if (state.lang !== "en" || zh == null) return zh;
    var d = dict();
    if (!d) return zh;
    var hit = d[norm(String(zh))];
    return hit == null ? zh : hit;
  }

  /* A node that is only full-width punctuation between inline elements ("、" between two links,
   * "（−9）" after a number) has no dictionary entry: map the marks to their ASCII forms. */
  var PUNCT = { "、": ", ", "，": ", ", "。": ". ", "：": ": ", "；": "; ", "！": "! ", "？": "? ", "（": " (", "）": ")" };
  function punct(s) {
    var out = s.replace(/[、，。：；！？（）]/g, function (c) {
      return PUNCT[c];
    });
    if (out === s || CJK.test(out)) return null;
    // Keep the space before "(" so "374（−9）" reads "374 (−9)"; translateText re-adds the space after.
    out = out.replace(/ {2,}/g, " ").replace(/\s+$/, "");
    return /^ \(/.test(out) ? out : out.replace(/^\s+/, "");
  }

  /* Original Chinese per text node / per element attribute, so zh can be restored exactly. */
  var textOrig = new WeakMap();
  var attrOrig = new WeakMap();
  var missing = new Set();

  function translateText(node, toEn) {
    if (toEn) {
      var cur = node.nodeValue;
      if (!CJK.test(cur)) return;
      var key = norm(cur);
      var d = dict();
      var en = d && d[key];
      if (en == null) en = punct(cur);
      if (en == null) {
        missing.add(key);
        return;
      }
      textOrig.set(node, cur);
      var lead = cur.match(/^\s*/)[0];
      var trail = cur.match(/\s*$/)[0];
      // Full-width punctuation carries its own gap; the English mark needs a space before the next inline element.
      if (!trail && /[，。：；、！？]$/.test(cur) && /[.,:;!?]$/.test(en)) trail = " ";
      if (/^[.,:;!?]/.test(en)) lead = "";
      node.nodeValue = lead + en + trail;
    } else if (textOrig.has(node)) {
      node.nodeValue = textOrig.get(node);
      textOrig.delete(node);
    }
  }

  function translateAttrs(el, toEn) {
    var saved = attrOrig.get(el);
    if (toEn) {
      var d = dict();
      ATTRS.forEach(function (name) {
        var v = el.getAttribute(name);
        if (!v || !CJK.test(v)) return;
        var en = d && d[norm(v)];
        if (en == null) {
          missing.add(norm(v));
          return;
        }
        if (!saved) {
          saved = {};
          attrOrig.set(el, saved);
        }
        saved[name] = v;
        el.setAttribute(name, en);
      });
    } else if (saved) {
      Object.keys(saved).forEach(function (name) {
        el.setAttribute(name, saved[name]);
      });
      attrOrig.delete(el);
    }
  }

  function walk(root, toEn) {
    var tw = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, {
      acceptNode: function (n) {
        if (n.nodeType === 1 && (n.tagName === "SCRIPT" || n.tagName === "STYLE")) return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      },
    });
    var n = root;
    while (n) {
      if (n.nodeType === 3) translateText(n, toEn);
      else if (n.nodeType === 1) translateAttrs(n, toEn);
      n = tw.nextNode();
    }
  }

  // Media with Chinese baked in: window.ARMIGO_EN_MEDIA lists stems that have an
  // English twin named <stem>_en.<ext> next to the original.
  function swapMedia(toEn) {
    var stems = window.ARMIGO_EN_MEDIA;
    if (!stems || !stems.length) return;
    var re = new RegExp("(media/|docs/(?:vla/)?)(" + stems.join("|") + ")(_en)?(\\.(?:png|jpg|mp4|webm|svg))", "");
    var touched = [];
    document.querySelectorAll("img[src], video[poster], source[src], a[href], [data-zoom]").forEach(function (el) {
      ["src", "poster", "href", "data-zoom"].forEach(function (name) {
        var v = el.getAttribute(name);
        if (!v || !re.test(v)) return;
        var nv = v.replace(re, function (_m, a, stem, _en, ext) {
          return a + stem + (toEn ? "_en" : "") + ext;
        });
        if (nv === v) return;
        el.setAttribute(name, nv);
        if (el.tagName === "SOURCE" && el.parentElement && el.parentElement.tagName === "VIDEO") {
          touched.push(el.parentElement);
        }
      });
    });
    touched.forEach(function (v) {
      var playing = !v.paused;
      var t = v.currentTime;
      v.load();
      if (t) {
        v.addEventListener("loadedmetadata", function once() {
          v.removeEventListener("loadedmetadata", once);
          try { v.currentTime = Math.min(t, v.duration || t); } catch (e) {}
        });
      }
      if (playing) {
        var p = v.play();
        if (p && p.catch) p.catch(function () {});
      }
    });
  }

  function applyLang(lang) {
    var toEn = lang === "en" && !!dict();
    document.documentElement.setAttribute("lang", toEn ? "en" : "zh-CN");

    var title = document.querySelector("title");
    var desc = document.querySelector('meta[name="description"]');
    document.title = toEn ? t(title.dataset.zh) : title.dataset.zh;
    desc.setAttribute("content", toEn ? t(desc.dataset.zh) : desc.dataset.zh);

    walk(document.body, toEn);
    swapMedia(toEn);
    if (toEn && missing.size && window.console) {
      console.warn("[armigo i18n] untranslated strings:", Array.from(missing));
    }
  }

  function syncButtons() {
    document.querySelectorAll('[data-control="lang"] [data-lang]').forEach(function (b) {
      var on = b.getAttribute("data-lang") === state.lang;
      b.classList.toggle("is-active", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
    document.querySelectorAll('[data-control="theme"] [data-theme]').forEach(function (b) {
      var on = b.getAttribute("data-theme") === state.theme;
      b.classList.toggle("is-active", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
  }

  function notice(msg) {
    var el = document.getElementById("toast");
    if (!el) return;
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(notice.timer);
    notice.timer = setTimeout(function () {
      el.hidden = true;
    }, 2600);
  }

  function setLang(lang) {
    if (lang === state.lang) return;
    state.lang = lang;
    write(STORE_LANG, lang);
    // Let page scripts re-render their runtime text first, then translate what is left.
    document.dispatchEvent(new CustomEvent("armigo:langchange", { detail: { lang: lang } }));
    applyLang(lang);
    syncButtons();
    if (lang === "en" && !dict()) {
      notice("This detail page is Chinese-only for now. The homepage is fully bilingual.");
    }
  }

  function setTheme(theme) {
    state.theme = theme;
    write(STORE_THEME, theme);
    document.documentElement.setAttribute("data-theme", theme);
    var cs = document.querySelector('meta[name="color-scheme"]');
    if (cs) cs.setAttribute("content", theme);
    syncButtons();
  }

  window.ARMIGO_PREFS = {
    t: t,
    get lang() {
      return state.lang;
    },
    get theme() {
      return state.theme;
    },
    setLang: setLang,
    setTheme: setTheme,
    /* Translate a subtree that a page script just rebuilt (no-op in zh). */
    refresh: function (root) {
      if (state.lang === "en" && dict()) walk(root || document.body, true);
    },
  };

  document.addEventListener("DOMContentLoaded", function () {
    var cs = document.querySelector('meta[name="color-scheme"]');
    if (cs) cs.setAttribute("content", state.theme);

    document.addEventListener("click", function (ev) {
      var lb = ev.target.closest('[data-control="lang"] [data-lang]');
      if (lb) {
        setLang(lb.getAttribute("data-lang"));
        return;
      }
      var tb = ev.target.closest('[data-control="theme"] [data-theme]');
      if (tb) setTheme(tb.getAttribute("data-theme"));
    });

    syncButtons();
    try {
      applyLang(state.lang);
    } finally {
      if (veil) veil.remove();
    }
  });
})();
