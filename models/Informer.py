import torch
import torch.nn as nn
from layers.RevIN import InformerRevIN as RevIN

class Informer(nn.Module):
    def __init__(self, enc_in, dec_in, c_out, seq_len, label_len, out_len,
                 factor=5, d_model=512, n_heads=8, e_layers=2, d_layers=3,
                 d_ff=2048, dropout=0.05, attn='prob', embed='timeF',
                 freq='h', activation='gelu', output_attention=False,
                 distil=True, mix=True, device=torch.device('cuda:0'),
                 use_revin=True,
                 revin_affine=True, revin_eps=1e-5):

        super(Informer, self).__init__()

        self.pred_len = out_len
        self.label_len = label_len
        self.attn = attn
        self.output_attention = output_attention
        self.use_revin = bool(use_revin)
        self.revin = RevIN(enc_in, affine=revin_affine, eps=revin_eps) if self.use_revin else None

        # Embeddings (positional embeddings NOT chaotic initialized)
        from layers.Embed import DataEmbedding
        self.enc_embedding = DataEmbedding(enc_in, d_model, embed, freq, dropout)
        self.dec_embedding = DataEmbedding(dec_in, d_model, embed, freq, dropout)

        # Select attention type
        from layers.SelfAttention_Family import FullAttention, ProbAttention, AttentionLayer
        Attn = ProbAttention if attn == 'prob' else FullAttention

        # ---------------- Encoder ----------------
        from layers.Transformer_EncDec import Encoder, EncoderLayer, ConvLayer
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        Attn(False, factor, attention_dropout=dropout,
                             output_attention=output_attention),
                        d_model, n_heads, mix=False
                    ),
                    d_model, d_ff, dropout=dropout,
                    activation=activation
                )
                for _ in range(e_layers)
            ],
            [
                ConvLayer(d_model) for _ in range(e_layers - 1)
            ] if distil else None,
            norm_layer=nn.LayerNorm(d_model)
        )

        # ---------------- Decoder ----------------
        from layers.Transformer_EncDec import Decoder, DecoderLayer
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        Attn(True, factor, attention_dropout=dropout,
                             output_attention=False),
                        d_model, n_heads, mix=mix
                    ),
                    AttentionLayer(
                        FullAttention(False, factor,
                                      attention_dropout=dropout,
                                      output_attention=False),
                        d_model, n_heads, mix=False
                    ),
                    d_model, d_ff,
                    dropout=dropout,
                    activation=activation
                )
                for _ in range(d_layers)
            ],
            norm_layer=nn.LayerNorm(d_model)
        )

        # Output projection layer
        self.projection = nn.Linear(d_model, c_out, bias=True)



    # ================================================================
    #  Forward Pass
    # ================================================================
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):

        if self.use_revin:
            x_enc = self.revin.normalize(x_enc)
            x_dec = self.revin.normalize_decoder_target(
                x_dec, self.label_len, target_index=-1
            )

        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(
            enc_out, attn_mask=enc_self_mask
        )

        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        dec_out = self.decoder(
            dec_out, enc_out,
            x_mask=dec_self_mask,
            cross_mask=dec_enc_mask
        )

        dec_out = self.projection(dec_out)
        forecast = dec_out[:, -self.pred_len:, :]

        if self.use_revin:
            forecast = self.revin.denormalize_target(
                forecast, target_index=-1
            )

        if self.output_attention:
            return forecast, attns

        return forecast
