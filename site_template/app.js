(function () {
  "use strict";

  function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeUrl(url) {
    if (!url || typeof url !== "string") return "";
    var trimmed = url.trim();
    if (/^https?:\/\//i.test(trimmed)) {
      return trimmed;
    }
    return "";
  }

  function buildSourceRegistry() {
    var list = [];
    var indexByUrl = Object.create(null);

    function register(sources) {
      if (!Array.isArray(sources)) return [];
      var nums = [];
      for (var i = 0; i < sources.length; i++) {
        var src = sources[i];
        if (!src) continue;
        var cleanUrl = safeUrl(src.url);
        if (!cleanUrl) continue;
        if (!indexByUrl[cleanUrl]) {
          list.push({
            url: cleanUrl,
            title: src.title || cleanUrl,
            accessed: src.accessed || ""
          });
          indexByUrl[cleanUrl] = list.length;
        }
        nums.push(indexByUrl[cleanUrl]);
      }
      return nums;
    }

    return { list: list, register: register };
  }

  function renderCitations(sources, registry) {
    var nums = registry.register(sources);
    if (!nums.length) return "";
    var links = nums.map(function (n) {
      return (
        '<a class="cite-link" href="#source-' + n +
        '" data-source-num="' + n +
        '" title="Jump to source ' + n + '">[' + n + "]</a>"
      );
    });
    return '<span class="cite-list">' + links.join("") + "</span>";
  }

  function renderClaimText(claim, registry, fallback) {
    if (!claim || !claim.value) {
      return '<span class="unavailable">' + escapeHtml(fallback || "Unavailable") + "</span>";
    }
    return escapeHtml(claim.value) + renderCitations(claim.sources, registry);
  }

  function formatCompactNumber(num, currency) {
    if (num === null || num === undefined || isNaN(num)) return "Unavailable";
    var abs = Math.abs(num);
    var prefix = currency ? escapeHtml(currency) + " " : "";
    if (abs >= 1e12) return prefix + (num / 1e12).toFixed(2) + "T";
    if (abs >= 1e9) return prefix + (num / 1e9).toFixed(2) + "B";
    if (abs >= 1e6) return prefix + (num / 1e6).toFixed(2) + "M";
    return prefix + Number(num).toLocaleString();
  }

  function renderPriceChart(history, currency) {
    if (!Array.isArray(history) || history.length < 2) return "";
    var points = history.filter(function (pt) {
      return pt && typeof pt.close === "number" && !isNaN(pt.close);
    });
    if (points.length < 2) return "";

    var width = 760;
    var height = 220;
    var padX = 16;
    var padY = 18;
    var closes = points.map(function (p) { return p.close; });
    var minVal = Math.min.apply(null, closes);
    var maxVal = Math.max.apply(null, closes);
    var span = maxVal - minVal || 1;

    var coords = points.map(function (pt, idx) {
      var x = padX + (idx / (points.length - 1)) * (width - padX * 2);
      var y = padY + (1 - (pt.close - minVal) / span) * (height - padY * 2);
      return { x: Number(x.toFixed(1)), y: Number(y.toFixed(1)), date: pt.date, close: pt.close };
    });

    var polyPoints = coords.map(function (c) { return c.x + "," + c.y; }).join(" ");
    var areaPoints =
      coords[0].x + "," + (height - padY) + " " +
      polyPoints + " " +
      coords[coords.length - 1].x + "," + (height - padY);

    var cur = currency ? escapeHtml(currency) + " " : "";
    var firstDate = escapeHtml(points[0].date || "");
    var lastDate = escapeHtml(points[points.length - 1].date || "");

    return (
      '<div class="chart-box">' +
        '<div class="chart-header">' +
          "<span>Price History (" + firstDate + " to " + lastDate + ")</span>" +
          "<span>Low: " + cur + minVal.toFixed(2) + " &middot; High: " + cur + maxVal.toFixed(2) + "</span>" +
        "</div>" +
        '<svg class="chart-svg" viewBox="0 0 ' + width + " " + height + '" role="img" aria-label="Stock price chart">' +
          '<polygon points="' + areaPoints + '" fill="var(--chart-area)" />' +
          '<polyline points="' + polyPoints + '" fill="none" stroke="var(--chart-line)" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" />' +
        "</svg>" +
      "</div>"
    );
  }

  function renderTopBar() {
    return (
      '<div class="top-bar">' +
        '<a class="back-link" href="../index.html">&larr; All company reports</a>' +
        '<button type="button" id="theme-toggle" class="theme-toggle" aria-label="Toggle color theme">Theme: Auto</button>' +
      "</div>"
    );
  }

  function renderHeader(data) {
    var entity = data.entity || {};
    var financials = data.financials || {};
    var ticker = financials.ticker || entity.ticker;
    var badge = ticker
      ? '<span class="badge">' + escapeHtml(ticker) + "</span>"
      : '<span class="badge badge-muted">Private</span>';
    var cleanSite = safeUrl(entity.website);
    var siteHtml = cleanSite
      ? '<a href="' + escapeHtml(cleanSite) + '" target="_blank" rel="noopener noreferrer">' + escapeHtml(cleanSite) + "</a>"
      : "<span>Website unavailable</span>";

    return (
      '<header class="report-header">' +
        '<div class="header-top">' +
          '<div class="header-title-group">' +
            "<h1>" + escapeHtml(entity.name || "Unknown Company") + "</h1>" +
            badge +
          "</div>" +
        "</div>" +
        '<p class="description">' + escapeHtml(entity.description || "") + "</p>" +
        '<div class="header-meta">' +
          "<span>Website: " + siteHtml + "</span>" +
          "<span>Generated on: " + escapeHtml(data.generated_on || "Unknown") + "</span>" +
        "</div>" +
      "</header>"
    );
  }

  function renderOverviewSection(profile, registry) {
    if (!profile) {
      return '<section><h2>Overview</h2><p class="unavailable">Data unavailable</p></section>';
    }
    var cards = [
      { label: "Headquarters", claim: profile.headquarters },
      { label: "Founded", claim: profile.founded },
      { label: "CEO", claim: profile.ceo },
      { label: "Parent Company", claim: profile.parent_company, fallback: "Independent / None" },
      { label: "Employees", claim: profile.employee_count }
    ];
    var grid = cards.map(function (c) {
      return (
        '<div class="stat-card">' +
          '<div class="stat-label">' + escapeHtml(c.label) + "</div>" +
          '<div class="stat-value">' + renderClaimText(c.claim, registry, c.fallback || "Unavailable") + "</div>" +
        "</div>"
      );
    }).join("");

    var storyBody = profile.origin_story
      ? '<p class="story-text">' + renderClaimText(profile.origin_story, registry) + "</p>"
      : '<p class="unavailable">Origin story unavailable</p>';

    return (
      '<section><h2>Company Overview</h2><div class="overview-grid">' + grid + "</div></section>" +
      "<section><h2>Origin &amp; Story</h2>" + storyBody + "</section>"
    );
  }

  function renderBusinessSection(business, registry) {
    if (!business) {
      return '<section><h2>What They Do</h2><p class="unavailable">Data unavailable</p></section>';
    }
    var parts = [];
    if (business.summary) {
      parts.push('<p class="story-text">' + renderClaimText(business.summary, registry) + "</p>");
    }
    if (business.business_model) {
      parts.push('<p class="story-text" style="margin-top:12px;"><strong>Business Model:</strong> ' + renderClaimText(business.business_model, registry) + "</p>");
    }
    if (Array.isArray(business.industries) && business.industries.length) {
      var tags = business.industries.map(function (ind) {
        return '<span class="tag">' + escapeHtml(ind) + "</span>";
      }).join("");
      parts.push('<div class="tag-row">' + tags + "</div>");
    }
    if (Array.isArray(business.products) && business.products.length) {
      var prodCards = business.products.map(function (p) {
        return (
          '<div class="sub-card">' +
            "<h3>" + escapeHtml(p.name) + renderCitations(p.sources, registry) + "</h3>" +
            "<p>" + escapeHtml(p.description) + "</p>" +
          "</div>"
        );
      }).join("");
      parts.push("<h3>Products &amp; Services</h3><div class=\"card-grid\">" + prodCards + "</div>");
    }
    if (!parts.length) {
      parts.push('<p class="unavailable">Data unavailable</p>');
    }

    var compHtml;
    if (!Array.isArray(business.competitors) || !business.competitors.length) {
      compHtml = '<section><h2>Competitors</h2><p class="unavailable">No sourced competitor comparisons found.</p></section>';
    } else {
      var rows = business.competitors.map(function (c) {
        return (
          "<tr>" +
            "<td><strong>" + escapeHtml(c.name) + "</strong>" + renderCitations(c.sources, registry) + "</td>" +
            "<td>" + escapeHtml(c.how_they_differ) + "</td>" +
          "</tr>"
        );
      }).join("");
      compHtml = (
        "<section><h2>Competitors</h2>" +
          '<div class="table-wrap"><table>' +
            "<thead><tr><th>Competitor</th><th>How They Differ</th></tr></thead>" +
            "<tbody>" + rows + "</tbody>" +
          "</table></div>" +
        "</section>"
      );
    }

    return "<section><h2>What They Do</h2>" + parts.join("") + "</section>" + compHtml;
  }

  function renderLeadershipSection(profile, registry) {
    if (!profile) {
      return '<section><h2>Leadership</h2><p class="unavailable">Data unavailable</p></section>';
    }
    var parts = [];
    if (profile.ceo) {
      parts.push(
        '<div class="stat-card" style="margin-bottom:16px;">' +
          '<div class="stat-label">Chief Executive Officer</div>' +
          '<div class="stat-value">' + renderClaimText(profile.ceo, registry) + "</div>" +
        "</div>"
      );
    }

    var founders = Array.isArray(profile.founders) ? profile.founders : [];
    var team = Array.isArray(profile.leadership_team) ? profile.leadership_team : [];

    if (founders.length) {
      var founderCards = founders.map(function (f) {
        return (
          '<div class="sub-card">' +
            "<h3>" + escapeHtml(f.name) + renderCitations(f.sources, registry) + "</h3>" +
            "<p>" + escapeHtml(f.role) + "</p>" +
          "</div>"
        );
      }).join("");
      parts.push("<h3>Founders</h3><div class=\"card-grid\">" + founderCards + "</div>");
    }

    if (team.length) {
      var teamCards = team.map(function (m) {
        return (
          '<div class="sub-card">' +
            "<h3>" + escapeHtml(m.name) + renderCitations(m.sources, registry) + "</h3>" +
            "<p>" + escapeHtml(m.role) + "</p>" +
          "</div>"
        );
      }).join("");
      parts.push("<h3>Executive Team</h3><div class=\"card-grid\">" + teamCards + "</div>");
    }

    if (!parts.length) {
      parts.push('<p class="unavailable">Leadership data unavailable</p>');
    }
    return "<section><h2>Leadership &amp; Founders</h2>" + parts.join("") + "</section>";
  }

  function renderNewsSection(news, registry) {
    if (!Array.isArray(news) || !news.length) {
      return '<section><h2>Latest News</h2><p class="unavailable">Data unavailable</p></section>';
    }
    var categories = ["all"];
    news.forEach(function (item) {
      var cat = (item.category || "other").toLowerCase();
      if (categories.indexOf(cat) === -1) categories.push(cat);
    });

    var filterHtml = "";
    if (categories.length > 2) {
      filterHtml = '<div class="filter-bar">' + categories.map(function (cat, idx) {
        return (
          '<button type="button" class="filter-pill' + (idx === 0 ? " active" : "") +
          '" data-news-filter="' + escapeHtml(cat) + '">' + escapeHtml(cat) + "</button>"
        );
      }).join("") + "</div>";
    }

    var items = news.map(function (item) {
      var cat = (item.category || "other").toLowerCase();
      return (
        '<article class="news-item" data-news-cat="' + escapeHtml(cat) + '">' +
          '<div class="news-meta">' +
            '<span class="cat-badge cat-' + escapeHtml(cat) + '">' + escapeHtml(cat) + "</span>" +
            "<span>" + escapeHtml(item.date || "") + "</span>" +
          "</div>" +
          "<h3>" + escapeHtml(item.headline) + renderCitations(item.sources, registry) + "</h3>" +
          "<p>" + escapeHtml(item.summary) + "</p>" +
        "</article>"
      );
    }).join("");

    return '<section><h2>Latest News</h2>' + filterHtml + '<div class="timeline">' + items + "</div></section>";
  }

  function renderFinancialsSection(financials, registry) {
    if (!financials) {
      return '<section><h2>Financials</h2><p class="unavailable">Data unavailable</p></section>';
    }
    registry.register(financials.sources);
    var parts = [];
    var cards = [];

    if (financials.is_public) {
      cards.push({ label: "Exchange / Ticker", html: escapeHtml((financials.exchange || "") + (financials.ticker ? " (" + financials.ticker + ")" : "")) || "Public" });
      cards.push({ label: "Share Price", html: financials.price !== null && financials.price !== undefined ? escapeHtml((financials.currency ? financials.currency + " " : "") + financials.price) : "Unavailable" });
      cards.push({ label: "Market Cap", html: formatCompactNumber(financials.market_cap, financials.currency) });
      cards.push({ label: "Latest Revenue", html: renderClaimText(financials.revenue_latest, registry) });
      if (financials.ipo) {
        cards.push({ label: "IPO", html: renderClaimText(financials.ipo, registry) });
      }
    } else {
      cards.push({ label: "Ownership", html: "Private Company" });
      cards.push({ label: "Valuation", html: renderClaimText(financials.valuation, registry) });
      cards.push({ label: "Latest Revenue", html: renderClaimText(financials.revenue_latest, registry) });
      if (financials.ipo) {
        cards.push({ label: "IPO Plans / Filing", html: renderClaimText(financials.ipo, registry) });
      }
    }

    var grid = cards.map(function (c) {
      return (
        '<div class="stat-card">' +
          '<div class="stat-label">' + escapeHtml(c.label) + "</div>" +
          '<div class="stat-value">' + c.html + "</div>" +
        "</div>"
      );
    }).join("");
    parts.push('<div class="overview-grid">' + grid + "</div>");

    if (financials.is_public) {
      parts.push(renderPriceChart(financials.price_history, financials.currency));
    } else if (Array.isArray(financials.funding_rounds) && financials.funding_rounds.length) {
      var rounds = financials.funding_rounds.map(function (r) {
        return "<li>" + renderClaimText(r, registry) + "</li>";
      }).join("");
      parts.push("<h3>Funding Rounds</h3><ul class=\"funding-list\">" + rounds + "</ul>");
    }

    if (financials.as_of) {
      parts.push('<p class="header-meta" style="margin-top:14px;">As of: ' + escapeHtml(financials.as_of) + "</p>");
    }

    return "<section><h2>Financials</h2>" + parts.join("") + "</section>";
  }

  function renderSourcesSection(registry) {
    if (!registry.list.length) {
      return '<section><h2>Sources</h2><p class="unavailable">No external sources recorded.</p></section>';
    }
    var items = registry.list.map(function (src, idx) {
      var num = idx + 1;
      var accessed = src.accessed ? " (accessed " + escapeHtml(src.accessed) + ")" : "";
      return (
        '<li id="source-' + num + '">' +
          '<a href="' + escapeHtml(src.url) + '" target="_blank" rel="noopener noreferrer">' +
            escapeHtml(src.title) +
          "</a><br />" +
          '<span class="source-url">' + escapeHtml(src.url) + accessed + "</span>" +
        "</li>"
      );
    }).join("");
    return '<section id="sources"><h2>Sources (' + registry.list.length + ')</h2><ol class="sources-list">' + items + "</ol></section>";
  }

  function renderFooter(warnings) {
    var warnHtml = "";
    if (Array.isArray(warnings) && warnings.length) {
      var items = warnings.map(function (w) {
        return "<li>" + escapeHtml(w) + "</li>";
      }).join("");
      warnHtml = (
        '<div class="warnings-box">' +
          "<h3>Critic Warnings &amp; Data Notes</h3>" +
          "<ul>" + items + "</ul>" +
        "</div>"
      );
    }
    return (
      '<footer class="report-footer">' +
        warnHtml +
        '<p class="disclaimer">AI-generated report grounded in public search results and market feeds &mdash; verify critical facts before relying on it.</p>' +
      "</footer>"
    );
  }

  function setupThemeToggle() {
    var btn = document.getElementById("theme-toggle");
    if (!btn) return;
    var root = document.documentElement;
    var modes = ["auto", "light", "dark"];
    var labels = { auto: "Theme: Auto", light: "Theme: Light", dark: "Theme: Dark" };

    var saved = localStorage.getItem("companylens-theme") || "auto";
    if (modes.indexOf(saved) === -1) saved = "auto";

    function apply(mode) {
      if (mode === "auto") {
        root.removeAttribute("data-theme");
      } else {
        root.setAttribute("data-theme", mode);
      }
      btn.textContent = labels[mode];
      localStorage.setItem("companylens-theme", mode);
    }

    apply(saved);
    btn.addEventListener("click", function () {
      var nextIdx = (modes.indexOf(saved) + 1) % modes.length;
      saved = modes[nextIdx];
      apply(saved);
    });
  }

  function setupTabsAndInteractions() {
    var tabButtons = Array.prototype.slice.call(document.querySelectorAll(".tab-btn"));
    var panels = Array.prototype.slice.call(document.querySelectorAll(".tab-panel"));
    if (!tabButtons.length) return;

    function activateTab(tabId, updateHash) {
      var showAll = tabId === "all";
      tabButtons.forEach(function (btn) {
        var isTarget = btn.getAttribute("data-tab") === tabId;
        btn.classList.toggle("active", isTarget);
        btn.setAttribute("aria-selected", isTarget ? "true" : "false");
      });
      panels.forEach(function (panel) {
        var pId = panel.getAttribute("data-panel");
        var visible = showAll || pId === tabId;
        panel.classList.toggle("active", visible);
      });
      if (updateHash) {
        try {
          history.replaceState(null, "", "#" + tabId);
        } catch (e) {
          window.location.hash = tabId;
        }
      }
    }

    tabButtons.forEach(function (btn, idx) {
      btn.addEventListener("click", function () {
        activateTab(btn.getAttribute("data-tab"), true);
      });
      btn.addEventListener("keydown", function (e) {
        if (e.key === "ArrowRight") {
          var next = tabButtons[(idx + 1) % tabButtons.length];
          next.focus();
          activateTab(next.getAttribute("data-tab"), true);
        } else if (e.key === "ArrowLeft") {
          var prev = tabButtons[(idx - 1 + tabButtons.length) % tabButtons.length];
          prev.focus();
          activateTab(prev.getAttribute("data-tab"), true);
        }
      });
    });

    // Clicking any [n] citation jumps to Sources tab and highlights that source
    document.addEventListener("click", function (e) {
      var link = e.target.closest && e.target.closest(".cite-link");
      if (!link) return;
      var srcNum = link.getAttribute("data-source-num");
      if (!srcNum) return;
      e.preventDefault();
      var allActive = document.querySelector('.tab-btn[data-tab="all"].active');
      if (!allActive) {
        activateTab("sources", false);
      }
      var targetEl = document.getElementById("source-" + srcNum);
      if (targetEl) {
        document.querySelectorAll(".sources-list li.highlighted").forEach(function (el) {
          el.classList.remove("highlighted");
        });
        targetEl.classList.add("highlighted");
        targetEl.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    });

    // News category filter pills
    document.addEventListener("click", function (e) {
      var pill = e.target.closest && e.target.closest("[data-news-filter]");
      if (!pill) return;
      var filter = pill.getAttribute("data-news-filter");
      document.querySelectorAll("[data-news-filter]").forEach(function (p) {
        p.classList.toggle("active", p === pill);
      });
      document.querySelectorAll(".news-item[data-news-cat]").forEach(function (item) {
        var show = filter === "all" || item.getAttribute("data-news-cat") === filter;
        item.style.display = show ? "" : "none";
      });
    });

    // Restore tab from URL hash if present
    var initialHash = (window.location.hash || "").replace(/^#/, "");
    var validTabs = tabButtons.map(function (b) { return b.getAttribute("data-tab"); });
    if (initialHash && validTabs.indexOf(initialHash) !== -1) {
      activateTab(initialHash, false);
    } else if (initialHash.indexOf("source-") === 0) {
      activateTab("sources", false);
    } else {
      activateTab("overview", false);
    }
  }

  function renderApp() {
    var root = document.getElementById("app");
    var data = window.COMPANY;
    if (!data) {
      root.innerHTML = '<section><h2>Error</h2><p class="unavailable">window.COMPANY data not found.</p></section>';
      return;
    }

    if (data.entity && data.entity.name) {
      document.title = data.entity.name + " — CompanyLens Report";
    }

    var registry = buildSourceRegistry();
    var overviewHtml = renderOverviewSection(data.profile, registry);
    var businessHtml = renderBusinessSection(data.business, registry);
    var leadershipHtml = renderLeadershipSection(data.profile, registry);
    var newsHtml = renderNewsSection(data.news, registry);
    var financialsHtml = renderFinancialsSection(data.financials, registry);
    var sourcesHtml = renderSourcesSection(registry);

    var leadershipCount =
      ((data.profile && Array.isArray(data.profile.founders) ? data.profile.founders.length : 0) +
       (data.profile && Array.isArray(data.profile.leadership_team) ? data.profile.leadership_team.length : 0));
    var newsCount = Array.isArray(data.news) ? data.news.length : 0;
    var sourcesCount = registry.list.length;

    var tabs = [
      { id: "overview", label: "Overview" },
      { id: "business", label: "Business & Competitors" },
      { id: "leadership", label: "Leadership", count: leadershipCount },
      { id: "news", label: "News", count: newsCount },
      { id: "financials", label: "Financials" },
      { id: "sources", label: "Sources", count: sourcesCount },
      { id: "all", label: "Full Report" }
    ];

    var navHtml = '<nav class="tabs-nav" role="tablist" aria-label="Report sections">' +
      tabs.map(function (t, idx) {
        var countBadge = typeof t.count === "number"
          ? '<span class="tab-count">' + t.count + "</span>"
          : "";
        return (
          '<button type="button" role="tab" class="tab-btn' + (idx === 0 ? " active" : "") +
          '" data-tab="' + t.id + '" aria-selected="' + (idx === 0 ? "true" : "false") + '">' +
            escapeHtml(t.label) + countBadge +
          "</button>"
        );
      }).join("") +
    "</nav>";

    var panelsHtml =
      '<div class="tab-panel active" role="tabpanel" data-panel="overview">' + overviewHtml + "</div>" +
      '<div class="tab-panel" role="tabpanel" data-panel="business">' + businessHtml + "</div>" +
      '<div class="tab-panel" role="tabpanel" data-panel="leadership">' + leadershipHtml + "</div>" +
      '<div class="tab-panel" role="tabpanel" data-panel="news">' + newsHtml + "</div>" +
      '<div class="tab-panel" role="tabpanel" data-panel="financials">' + financialsHtml + "</div>" +
      '<div class="tab-panel" role="tabpanel" data-panel="sources">' + sourcesHtml + "</div>";

    root.innerHTML =
      renderTopBar() +
      renderHeader(data) +
      navHtml +
      "<main>" + panelsHtml + "</main>" +
      renderFooter(data.warnings);

    setupThemeToggle();
    setupTabsAndInteractions();
  }

  renderApp();
})();
