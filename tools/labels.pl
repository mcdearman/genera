# Short captions from Open Images' verified labels (see src/Captions.idl):
#   perl tools/labels.pl <names.tsv> <ids file, or -> <max labels> <temp file> < labels.csv
# names.tsv: `label id <TAB> phrase <TAB> 1 if curated` ("a dog", "grass"),
# where curated labels are src/Categories.idl's everyday ones; the ids file: the
# images wanted, one per line (with `-`, all). The labels CSV (ImageID, Source,
# LabelName, Confidence), sorted by image, comes on stdin. Prints
# `image id <TAB> a photo of a frisbee, a dog and grass`: at most `max labels`
# of an image's positively verified labels, the curated ones first, rarest
# first (a frisbee before a person), then the others, commonest first (the
# rarest of all are abstract: "peace", "brutalist architecture").
use strict; use warnings;
my ($namesFile, $availFile, $max, $tmp) = @ARGV;
my (%idx, @phrase, @curated);
open(my $n, '<', $namesFile) or die "names: $!";
while (<$n>) { chomp; my ($mid, $p, $c) = split /\t/; next unless defined $p && length $p && $p ne '-'; $idx{$mid} = scalar @phrase; push @phrase, $p; push @curated, ($c // 0) + 0 } close $n;
my %have; my $any = 0;
if ($availFile ne '-') { open(my $f, '<', $availFile) or die "available: $!"; while (<$f>) { chomp; s/\r$//; $have{$_} = 1 } close $f; $any = scalar(keys %have) > 1 }
my @count = (0) x scalar @phrase; my $cur = ''; my @labs;
open(my $out, '>', $tmp) or die "tmp: $!";
sub flush { if (@labs) { my %s; @labs = grep { !$s{$_}++ } @labs; $count[$_]++ for @labs; print $out "$cur\t" . join(';', @labs) . "\n" } @labs = () }
while (<STDIN>) {
  next if $. == 1 || /^ImageID,/;
  s/\r?\n$//;
  my ($id, $src, $mid, $conf) = split /,/;
  if ($id ne $cur) { flush(); $cur = $id }
  next if $any && !$have{$id};
  next unless $conf + 0 == 1 && exists $idx{$mid};
  push @labs, $idx{$mid};
}
flush(); close $out;
open(my $in, '<', $tmp) or die "tmp: $!";
while (<$in>) {
  chomp; my ($id, $l) = split /\t/;
  my @ls = sort { $curated[$b] <=> $curated[$a] || ($curated[$a] ? $count[$a] <=> $count[$b] : $count[$b] <=> $count[$a]) || $a <=> $b } split /;/, $l;
  # Some labels share a name ("Gold" twice): each phrase once.
  my %seen; my @p = grep { !$seen{$_}++ } map { $phrase[$_] } @ls;
  @p = @p[0 .. $max - 1] if @p > $max;
  my $text = @p == 1 ? $p[0] : join(', ', @p[0 .. $#p - 1]) . ' and ' . $p[-1];
  print "$id\ta photo of $text\n";
}
close $in; unlink $tmp;
