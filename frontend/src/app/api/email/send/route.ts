import { NextRequest, NextResponse } from "next/server";
import nodemailer from "nodemailer";

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const { type, to, name, token, origin } = body as {
      type: "verify" | "reset";
      to: string;
      name?: string;
      token: string;
      origin?: string;
    };

    if (!to || !token || !type) {
      return NextResponse.json({ error: "Missing required email fields." }, { status: 400 });
    }

    const baseUrl = origin || process.env.NEXT_PUBLIC_APP_URL || "http://localhost:3000";
    const actionUrl =
      type === "verify"
        ? `${baseUrl}/login?verifyToken=${encodeURIComponent(token)}`
        : `${baseUrl}/forgot-password?resetToken=${encodeURIComponent(token)}`;

    const subject =
      type === "verify"
        ? "Verify your Looma ResearchLens account"
        : "Reset your Looma ResearchLens password";

    const html = `
      <div style="font-family:Inter,Arial,sans-serif;background:#070d1c;color:#e2e8f0;padding:32px;border-radius:16px;max-width:560px;margin:0 auto;border:1px solid #1e293b;">
        <h2 style="color:#22d3ee;margin:0 0 12px;">Looma ResearchLens</h2>
        <p style="margin:0 0 16px;font-size:15px;">Hi ${name || "Researcher"},</p>
        <p style="margin:0 0 24px;font-size:14px;line-height:1.6;color:#cbd5e1;">
          ${
            type === "verify"
              ? "Welcome to Looma ResearchLens. Please verify your email address to activate full research account features."
              : "We received a request to reset your Looma ResearchLens password. This link is valid for 1 hour."
          }
        </p>
        <a href="${actionUrl}" style="display:inline-block;background:linear-gradient(90deg,#22d3ee,#6366f1);color:#020617;font-weight:700;text-decoration:none;padding:12px 24px;border-radius:10px;font-size:14px;">
          ${type === "verify" ? "Verify Email Address" : "Reset Password"}
        </a>
        <p style="margin:24px 0 0;font-size:12px;color:#64748b;">
          If the button does not work, copy and paste this URL:<br/>
          <span style="color:#94a3b8;word-break:break-all;">${actionUrl}</span>
        </p>
      </div>
    `;

    const smtpUser = process.env.BREVO_SMTP_USER;
    const smtpKey = process.env.BREVO_SMTP_KEY;
    const fromEmail = process.env.BREVO_FROM_EMAIL || smtpUser || "noreply@looma-research.app";

    if (!smtpUser || !smtpKey) {
      return NextResponse.json({
        sent: false,
        provider: "brevo-nodemailer-dev-preview",
        message: "Brevo SMTP credentials not configured in .env.local; returning dev action URL.",
        previewUrl: actionUrl,
      });
    }

    const transporter = nodemailer.createTransport({
      host: process.env.BREVO_SMTP_HOST || "smtp-relay.brevo.com",
      port: Number(process.env.BREVO_SMTP_PORT || 587),
      secure: false,
      auth: {
        user: smtpUser,
        pass: smtpKey,
      },
    });

    await transporter.sendMail({
      from: `"Looma ResearchLens" <${fromEmail}>`,
      to,
      subject,
      html,
    });

    return NextResponse.json({
      sent: true,
      provider: "brevo-nodemailer",
      message: `Email sent via Brevo SMTP to ${to}.`,
    });
  } catch (err) {
    return NextResponse.json(
      { error: err instanceof Error ? err.message : "Failed to send email." },
      { status: 500 }
    );
  }
}
